# nefz

**Makes Nikon raw photos smaller, and gives back exactly the same file.**

![A cartoon that explains how nefz guesses each number in a photo and stores only its mistakes](docs/explainer.gif)

<sub>[Watch it as a video, with sound](docs/explainer.mp4) (52 seconds)</sub>

Storage keeps getting more expensive, and raw photos are big. `nefz` packs a Nikon raw (`.NEF`) about **22% smaller** than the camera does. It's lossless: when you unpack it, every byte is back, so it's the same file with the same checksum.

> **Who is this for?** Someone who's broke, can't buy another drive at today's prices, and is desperate to squeeze out every last byte to make room for new photos, **without losing anything from the old ones**. If you can afford more storage, buy more storage. It's simpler.

It comes as a command, a gallery window for browsing and unpacking photos, and a careful script for whole drives.

> [!WARNING]
> This is a personal project, tested on photos from a handful of cameras. It can delete your originals if you ask it to. **Keep a backup**, and start with a copy of one folder.

## How it works

1. **A photo is a wall of numbers.** Each tiny square has one number that says how bright it is. One photo has about 45 million of them.
2. **We play a guessing game.** Squares next to each other are usually almost the same. If the neighbours say 51, 52 and 51, you'd guess 52.
3. **We only write down the mistake.** The real number was 53, so we write "+1". That's much shorter than writing "53".
4. **Mistakes we see a lot get the shortest codes.** Tiny mistakes happen all the time, so they get tiny codes. Big ones are rare, so it's fine if theirs are long.
5. **To unpack, we play the game backwards.** We make the same guess, add the mistake, and get the real number. Every single time.

**Why not even smaller?** Photos have tiny random speckles, called noise. Nobody can guess something random, so it all has to be written down.

The cartoon simplifies a few things. Real numbers go up to 16,383, a real guess looks at up to 87 neighbours, and the camera already plays an easy version of this game, which `nefz` replaces with a better one. The full story, with code you can run, is in [How the compression works](docs/how-compression-works.md).

## Results

<!-- results -->
Measured on 55 random Nikon photos from a real library. Every one was restored and matched its original byte for byte.

| Camera | ISO | Smaller by |
|---|---|---|
| Nikon Z 8, Z f, Z 6 | up to 100 | 28.2% |
| | 101–400 | 23.9% |
| | 401–1600 | 17.2% |
| | 1601–6400 | 13.3% |
| | above 6400 | 12.4% |

On an M1 Pro, a 56 MB Z 8 photo takes 2.3 s to compress, including a full test restore, and 1.1 s to restore.

**What it can't shrink:** Nikon High Efficiency raws (HE, HE★), and lossy or uncompressed raws. It recognises those and leaves them as they are.

> **A note on Fuji:** I happen to have a Fuji camera too (a GFX100RF), so I extended the project to its lossless `.RAF` files. It works, but the benefit is low: about 6%, because Fuji's own compression is already good.

## Use it

You need [uv](https://docs.astral.sh/uv/) and [Rust](https://rustup.rs). It's been used on macOS only.

```bash
git clone https://github.com/thanhphamvan/nikon-raw-compress.git
cd nikon-raw-compress
uv sync                                        # builds the Rust core, takes a minute

uv run nefz compress ~/Pictures/Trip           # originals go to the Trash
uv run nefz gallery ~/Pictures/Trip            # browse, restore, open in an editor
uv run nefz restore ~/Pictures/Trip/*.nefz     # put the raws back
uv run nefz check ~/Pictures/Trip --deep       # test-restore everything
```

Each photo is compressed to a temporary file, read back, unpacked and compared with the original. Only if all bytes match does the original go.

**Not sure you trust it?** Good. This works on a copy of a folder, and compares everything with the Mac's own `shasum` and `cmp`:

```bash
bash trial.sh ~/Pictures/Trip
```

**A whole drive:** works folder by folder in batches. It restores a random 5% of each batch, checks it with `shasum` and `cmp`, and only then deletes that batch's originals. You can stop it at any time and run it again to continue.

```bash
uv run python compress_drive.py /Volumes/Photos --plan    # only show what there is to do
uv run python compress_drive.py /Volumes/Photos
```

## The Nikon NEF format

Nikon doesn't publish how its raw data is stored. This is what `nefz` relies on. It follows what open-source raw converters (dcraw, LibRaw) worked out, and was checked against files from a Z 8 and a Z f. Other models can differ.

### The container

A NEF is a little-endian **TIFF** file. It starts with `49 49 2A 00` and the position of the first *directory* (IFD): a list of tags, 12 bytes each, that hold a value or point to one.

```text
NEF file
├─ header            "II*\0", position of IFD0
├─ IFD0              camera maker and model, orientation
│  ├─ 0x8769 ──────► EXIF: date, ISO, exposure
│  │                 └─ 0x927C ──► maker note: Nikon's private tags
│  └─ 0x014A ──────► SubIFDs, one per picture in the file:
│                    0  largest JPEG preview
│                    1  THE RAW PHOTO        ◄── about 93% of the file
│                    2  smaller JPEG preview
│                    3  384 × 256 thumbnail, 8 bits
│                    4  384 × 256 raw thumbnail, 12 bits
└─ the data that all those tags point to
```

The raw photo's directory, from a Z 8:

| Tag | Name | Value |
|---|---|---|
| `0x0100`, `0x0101` | Width, height | 8280 × 5520 |
| `0x0102` | Bits per sample | 14 |
| `0x0103` | Compression | 34713 (Nikon) |
| `0x0106` | Kind of picture | 32803 (colour filter array) |
| `0x0111`, `0x0117` | Position and size of the data | one single strip |
| `0x828E` | Colour pattern | `00 01 01 02`: red, green / green, blue |

Two things can trip you up. The raw thumbnail has the same compression number as the photo, so pick the biggest. High Efficiency raws do too, but they have no tag `0x0096` (below).

### The maker note

It starts with `Nikon\0`, a version, and then, 10 bytes in, **a second TIFF header**. Positions inside it count from that header, not from the start of the file. The tags that matter:

| Tag | What | Example |
|---|---|---|
| `0x003D` | Black level for each colour: what a pixel reads with no light | 1008 × 4 |
| `0x0096` | How the raw data is coded | see below |

`0x0096` begins like this for 14-bit lossless:

| Byte | Content |
|---|---|
| 0–1 | `46 30`: 14-bit lossless |
| 2–9 | Four starting values, 2 bytes each: first and second pixel of even rows, then of odd rows. 2048 in every file we looked at |

### The raw data

There's one number from 0 to 16,383 per pixel, left to right and top to bottom. Each is stored as the **difference from the previous pixel of the same colour**, two to the left. The first two pixels of a row use the same column two rows up instead, or the starting values at the top of the photo.

A difference is written as a Huffman code for **how many bits it needs**, followed by those bits:

| Bits needed | Code | | Bits needed | Code | | Bits needed | Code |
|---|---|---|---|---|---|---|---|
| 7 | `00` | | 4 | `1100` | | 2 | `111101` |
| 6 | `010` | | 10 | `1101` | | 0 | `111110` |
| 8 | `011` | | 3 | `11100` | | 1 | `1111110` |
| 5 | `100` | | 11 | `11101` | | 13 | `11111110` |
| 9 | `101` | | 12 | `111100` | | 14 | `11111111` |

Positive differences are stored as they are. Negative ones get 2ⁿ − 1 added, so their first bit is always 0.

**Example:** the pixel to the left was 1327 and this one is 1236. The difference is −91, which needs 7 bits: code `00`. Then −91 + 127 = 36, in 7 bits: `0100100`. Together `000100100`, so 9 bits instead of 14.

That one table is used for every photo, whether it's a clean blue sky or a noisy night. It's quick and easy on the battery, which is what a camera needs. It's also why there's room left: `nefz` looks at many more neighbours and learns the codes from each photo.

The code for this is short: [`core/src/tiff.rs`](core/src/tiff.rs) reads the tags, [`core/src/nikon.rs`](core/src/nikon.rs) decodes the pixels and encodes them again bit for bit. The [`.nefz` format](docs/how-compression-works.md#7-the-nefz-file-format) is written down too.

## Development guide

| Where | What |
|---|---|
| `core/` | The codec, in Rust. `nikon.rs` undoes and redoes the camera's coding (`fuji.rs` does it for Fuji), `pixel.rs` predicts and codes pixels, `container.rs` reads and writes `.nefz` |
| `nefz/` | The Python app. `library.py` handles files safely, `cli.py` is the command, `app.py` and `web/` are the gallery |
| `compress_drive.py` | The script for whole drives |
| `raw_codec.py` | The first Python prototype. The documentation's examples use it |
| `docs/video/` | Source of the cartoon |

```bash
uv sync                        # install, and build the Rust core
(cd core && cargo test)        # codec tests, no photos needed
uv run pytest                  # safety tests, need your own photos
```

`uv run` rebuilds the Rust core when its code changes. The safety tests kill the program halfway, damage files and fill in for a broken Trash, and check that no photo is ever lost. They need a few raw photos of your own: [samples/README.md](samples/README.md) lists which.

Rules worth keeping:

- **The decoder uses whole numbers only.** Decimal rounding can differ between computers, and one wrong bit spoils the rest of the photo.
- **Anything that changes the stored bytes needs a new format name.** The name is `MAGIC` in `container.rs`. Contexts, learning rates and the order of steps in `pixel.rs` all count.
- **An original is only removed after its archive was read back and compared.** If you touch `Library.compress` or `compress_drive.py`, run all tests.
- **Never commit photos.** `.gitignore` blocks raws, JPEGs, `.nefz` files and logs.

**Adding a camera:** teach `info` in `nikon.rs` to recognise it, and make `encode(decode(x))` give back exactly `x`. The prediction after that works for any sensor with a 2 × 2 colour pattern.

## Benchmark

```bash
uv run python benchmark.py ~/Pictures                       # 20 random raws
uv run python benchmark.py ~/Pictures --sample 100          # more of them
uv run python benchmark.py ~/Pictures --sample 100 --seed 7 # a different 100
```

It only reads your photos. For each one it prints the size saved, the time to compress and restore, and whether the restored file has the same SHA-256:

```text
camera                      ISO      MB  smaller  compress  restore  same bytes
NIKON Z f                   320    28.4    24.0%    2.32 s   0.99 s  yes
NIKON Z f                   640    30.4    20.2%    1.48 s   0.64 s  yes
```

For numbers you can compare:

- **Close other programs.** The codec uses every processor core. (The example above ran on a busy computer, so its times are slow.)
- **Compare photos at the same ISO.** Noise decides most of the result, so a set of night photos always looks worse than a set of landscapes.
- **Use the same `--seed` and photos** before and after a change.
- **Times leave out reading the photo**, but a real run doesn't. With a slow drive, the drive decides how long it takes.
