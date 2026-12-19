# How the compression works

`nefz` makes a Nikon or Fujifilm raw file smaller and can rebuild the original exactly, byte for byte. This document explains how, for someone who knows some Python, image processing and signal processing.

**The idea in one paragraph.** The camera already compresses its raw files, but with a simple method that suits its battery and shooting speed. We undo the camera's compression to get the sensor values back, then compress those values again with a method that predicts each pixel much better and spends far more computing time. To restore, we decode our version and redo the camera's compression exactly.

```mermaid
flowchart LR
    A[Raw file] --> B[Undo the camera's<br/>compression]
    B --> C[Sensor values]
    C --> D[Predict each pixel]
    D --> E[Code the<br/>prediction error]
    E --> F[.nefz]
    A -- previews --> H[Lepton] --> F
    A -- tags --> G[LZMA] --> F
```

The examples use one Nikon Z 8 photo, and follow **one red pixel** through every step. You can run them from the project folder, in order, with `uv run python`. Put a lossless 14-bit NEF of your own at `samples/a.NEF` first. Your numbers will be different, as the photo used here isn't part of the repo.

## 1. What's inside a NEF

A NEF is a TIFF file: a list of tags that point to blocks of data. [The README](../README.md#the-nikon-nef-format) has the details. The blocks that matter here are:

- **Tags and previews:** camera settings, and smaller JPEG versions of the photo. About 3.4 MB in our example.
- **The raw strip:** one 14-bit number per pixel, compressed by the camera. The other 46.5 MB.

```python
import numpy as np
import raw_codec as proto  # the Python prototype this program grew out of

nef = open("samples/a.NEF", "rb").read()
h, w, start, size, first = proto._parse(nef)
strip = np.frombuffer(nef, np.uint8, size, start)
img, _ = proto._huff_decode(strip, h, w, np.array(first, np.int32), proto.LUT_SYM, proto.LUT_LEN)

print(h, w)                          # 5520 8280
print(len(nef), size)                # 49889808 46533136
print(round(size * 8 / (h * w), 2))  # 8.14
print(img[2612, 4254])               # 1236
```

So the sensor gives 14 bits per pixel, and Nikon stores it in 8.14. That last number is our red pixel, at row 2612, column 4254.

Rust: `nikon::info` finds the strip.

## 2. Undoing Nikon's compression

Nikon guesses that each pixel equals the **previous pixel of the same colour in its row**, and stores only the difference. Colours alternate along a row (red, green, red, green), so that's two pixels to the left.

```python
left = int(img[2612, 4252])
diff = 1236 - left
print(left, diff)  # 1327 -91
```

A difference is written in two parts:

1. **How many bits it needs.** 91 needs 7 bits. Each bit count has its own short code, and common ones get shorter codes (Huffman coding). The code for 7 is 2 bits long.
2. **The difference itself**, in those 7 bits.

That makes **9 bits** for this pixel.

This leaves room to improve in three ways:

- **The guess is weak.** It uses one neighbour, and ignores the row above and the other colours.
- **The codes never change.** One table serves every photo, whether it's a clean ISO 64 sky or a noisy ISO 12,800 one.
- **Codes are whole bits.** If something is 90% certain it's worth 0.15 bits, but a Huffman code can't be shorter than 1.

Rust: `nikon::decode`, and `nikon::encode` for the way back.

**Fujifilm** works the same way up to here, with different details. The image is stored in vertical strips 768 pixels wide. Each pixel is predicted from up to four neighbours, and the code adapts to how large recent errors were (adaptive Golomb coding). That's a much better method than Nikon's, so there's less left to save. From the next step on, both cameras share the same code. Rust: `fuji::decode` and `fuji::encode`.

## 3. Predicting each pixel

A sensor sees one colour per pixel, in a repeating 2 × 2 pattern: red and green on one row, green and blue on the next. We split the image into four half-size images (red, two greens, blue) and code them one after the other: **green 1, green 2, blue, red**. Green goes first because it has the most detail in common with the others.

Our red pixel is coded last, so it can use 87 known values:

```text
      same colour                    green 1, green 2, blue
   x  x  x  x  x   two rows up         x  x  x  x  x
   x  x  x  x  x   row above           x  x  x  x  x
   x  x  ?         same row            x  x  o  x  x    5 x 5 block around
                                       x  x  x  x  x    the same position
        12 values                      x  x  x  x  x    25 values each
```

The restore program decodes in the same order, so it has exactly the same values available and makes exactly the same prediction.

**The prediction is a weighted sum of those values.** The weights come from **least squares**: take about a million pixels of this photo, and find the weights that would have predicted them with the smallest squared error. It's the same maths as fitting a line through points, with 87 inputs instead of 1.

One set of weights isn't enough, because a smooth sky and sharp hair need different ones. So pixels are sorted into **80 classes** (10 levels of brightness × 8 levels of texture), each with its own weights. The weights are stored in the file and take about 20 kB.

Here is the real prediction for our pixel, with the weights read from a real `.nefz` file:

```python
import lzma, struct
from nefz import _core

_core.compress("samples/a.NEF", "/tmp/example.nefz")
z = open("/tmp/example.nefz", "rb").read()

blocks, at = [], 78  # the blocks start after a 78-byte header, see section 7
while at < len(z) - 32:
    n, = struct.unpack_from("<I", z, at)
    blocks.append(z[at + 4 : at + 4 + n])
    at += 4 + n
weights = lzma.decompress(blocks[-9])  # just before the 8 strips of pixels
red = weights[-(56 + 80 * 88 * 4):]          # red is the last of the four colours
limits = np.frombuffer(red[:56], "<i8")      # 7 limits between the 8 texture levels
red = np.frombuffer(red[56:], "<i4").reshape(80, 88) / 2**14

# the four colours, in coding order
g1, g2, b, r = (img[y::2, x::2].astype(int) for y, x in ((0, 1), (1, 0), (1, 1), (0, 0)))

def predict(y, x):
    """Prediction for a red pixel, and its class."""
    bright = max((r[y, x - 1] + r[y - 1, x]) // 2 - 1000, 0)
    texture = abs(r[y, x - 1] - r[y, x - 2]) + abs(r[y - 1, x] - r[y - 2, x]) + abs(r[y - 1, x - 1] - r[y - 1, x + 1])
    texture += sum(abs(c[y, x - 1] - c[y, x + 1]) + abs(c[y - 1, x] - c[y + 1, x]) for c in (g1, g2, b)) * 3 // 6
    level = min(max(int(bright).bit_length() - 3, 0), 9)
    group = level * 8 + (limits <= texture**2 * 256 // (bright + 100)).sum()
    same = [r[y - 2, x - 2 : x + 3], r[y - 1, x - 2 : x + 3], r[y, x - 2 : x]]
    others = [c[y - 2 : y + 3, x - 2 : x + 3].ravel() for c in (g1, g2, b)]
    values = np.concatenate(same + others) - 1000  # 1000 is just below "black"
    return int(1000 + red[group, :-1] @ values + red[group, -1] + 0.5), group

print(predict(2612 // 2, 4254 // 2)[0])  # 1263
```

We predict **1263** and the real value is 1236: an error of −27, where Nikon had −91. This pixel sits on an edge, so both guesses are worse than usual. Over the whole colour, our error is a bit more than half of Nikon's:

```python
rng = np.random.default_rng(0)
spots = [(rng.integers(50, h // 2 - 50), rng.integers(50, w // 2 - 50)) for _ in range(5000)]
nikon = [abs(r[y, x] - r[y, x - 1]) for y, x in spots]
ours = [abs(r[y, x] - predict(y, x)[0]) for y, x in spots]
print(round(np.mean(nikon), 1), round(np.mean(ours), 1))  # 16.1 9.3
```

There's one more small correction. If predictions in similar surroundings have been a little too high on average, the coder lowers the next one by that amount.

Rust: `pixel::class` picks the class, `pixel::fit` finds the weights, `pixel::code_plane` predicts.

## 4. Coding the error

Now we store the error, −27, in as few bits as possible. Two ideas do the work.

**Errors come in neighbourhoods.** Where the last few predictions were off by 30, the next one probably will be too. In a smooth area they're all off by 3. So before coding a pixel, we look at the errors of the pixels around it, in this colour and the ones before, and choose a **context**: one of 64 noise levels × 26 brightness levels. Each context keeps its own running statistics of what happened there before. A second, differently chosen context does the same, and the two are averaged.

**Arithmetic coding makes good guesses cheap.** It codes yes/no decisions, and each one costs $-\log_2(p)$ bits, where $p$ is the chance we gave to the answer that turned out right:

| We gave the right answer a chance of | Cost |
|---|---|
| 50% | 1 bit |
| 90% | 0.15 bits |
| 99% | 0.014 bits |
| 10% | 3.3 bits |

Huffman coding can't go below 1 bit per symbol. Arithmetic coding can, because it doesn't give each decision its own bits: it narrows down one long number, a little for a likely answer and a lot for a surprising one.

The error is turned into yes/no decisions in this order:

1. **Size:** how many bits does 27 need? The answer is 5. The context already suggests a usual size, so we start there and go up or down one step at a time: "More than 4? More than 5?" That takes 2 or 3 questions, and most cost very little.
2. **The two bits below the leading one:** 27 is `11011`, so `10`. These are guessed from the context too.
3. **The other bits and the sign:** these are as good as coin flips, so they're stored as they are, at 1 bit each. Coding them would only cost time.

Over the whole photo this comes to **5.73 bits per pixel, where Nikon needs 8.14**.

Each decision updates its context's statistics, quickly at first and slowly later. The restore program makes the same updates, so both always agree and the statistics never have to be stored.

Rust: `pixel::Coder` is the arithmetic coder, `pixel::Bit` holds one running chance, `pixel::code_plane` chooses contexts.

## 5. Why it stops where it does

Part of every pixel value is random. Light arrives as single photons, so even a perfectly even grey wall gives slightly different values at each pixel. The electronics add some more. **Nothing can predict random noise**, and a lossless file has to store all of it.

That sets a floor. For noise with a bell-curve shape and a standard deviation of $\sigma$, storing it costs at least this many bits per pixel, on average:

$$\log_2(\sigma\sqrt{2\pi e}) \approx \log_2(\sigma) + 2.05$$

**Each time the noise doubles, every pixel costs 1 more bit.** That's the whole reason high-ISO photos compress less.

You can estimate the floor from a photo. Cut it into 8 × 8 patches, remove any gradual slope, and measure what's left. In the flattest patches that is nearly pure noise:

```python
def noise_floor(img):
    """Estimated bits per pixel needed for noise alone."""
    y, x = np.mgrid[:8, :8] - 3.5
    flat = np.stack([np.ones(64) / 8, y.ravel() / np.linalg.norm(y), x.ravel() / np.linalg.norm(x)])
    bits = []
    for colour in (img[0::2, 0::2], img[0::2, 1::2], img[1::2, 0::2], img[1::2, 1::2]):
        rows, cols = colour.shape[0] // 8, colour.shape[1] // 8
        p = colour[: rows * 8, : cols * 8].astype(float).reshape(rows, 8, cols, 8).swapaxes(1, 2).reshape(-1, 64)
        spread = ((p - p @ flat.T @ flat) ** 2).sum(1) / 61  # variance left without level and slope
        level = p.mean(1)
        for part in np.array_split(np.argsort(level), 40):   # 40 brightness levels, as noise depends on brightness
            variance = np.quantile(spread[part], 0.25) + 1 / 12  # the flattest quarter; 1/12 is for rounding
            bits.append(0.5 * np.log2(2 * np.pi * np.e * variance))
    return np.mean(bits)

print(round(noise_floor(img), 2))  # 5.38
```

| Photo | Nikon | `nefz` | Estimated noise floor |
|---|---|---|---|
| Z 8, ISO 64 | 8.14 | 5.73 | 5.38 |
| Z 8, ISO 5000 | 9.90 | 8.83 | 8.55 |

(Bits per pixel.) Both end up about 0.3 bits above the floor. At ISO 64 Nikon left 2.8 bits of room; at ISO 5000 only 1.4. The floor is an estimate, because no patch is perfectly flat, but it shows that a cleverer method has little left to gain.

## 6. Getting the exact file back

The original file can be rebuilt exactly because every step can be reversed:

- **Pixels:** the same predictions plus the stored errors give the same values. The decoder only uses whole numbers, because decimal rounding can differ between computers.
- **Nikon's compression:** it has no choices in it. The same pixels always give the same bytes, so we run it again. The last, partly filled byte is stored separately, because its unused bits could be anything.
- **Fujifilm's compression:** also has no choices in it. Its header, with the size of each vertical strip, is stored as it is.
- **Previews:** JPEGs are recompressed with Lepton, a method made by Dropbox that gives back the exact same JPEG and is about 20% smaller. A preview it can't reproduce exactly is stored like the tags.
- **Tags and everything else:** stored as they are, with ordinary LZMA compression.

We don't just trust this, we test it for every photo:

```mermaid
flowchart TD
    A[Compress the raw to a temporary file] --> B[Read that file again and restore it in memory]
    B --> C{Same bytes<br/>as the raw?}
    C -- no --> D[Remove the temporary file,<br/>keep the raw]
    C -- yes --> E[Give it its final name<br/>and update the index]
    E --> F[Only now: move the raw<br/>to the Trash, or delete it]
```

If the power fails at any point, either the raw is still there, or a tested `.nefz` is.

The `.nefz` file also holds the SHA-256 of the original (a fingerprint that changes if any byte does), and every later restore is checked against it. A damaged file gives an error, never a subtly wrong photo. It can't be repaired, though, so **keep a backup**.

Rust: `container::pack` and `Header::unpack`. Python: `Library.compress` in `nefz/library.py`.

## 7. The `.nefz` file format

Written down so the files can be read without this program. Numbers are little-endian; a *block* is a 4-byte length followed by that many bytes.

| Starts at | Size | Content |
|---|---|---|
| 0 | 5 | `NEFZ3` |
| 5 | 32 | SHA-256 of the original file |
| 37 | 8 | Original size in bytes |
| 45 | 8 | Original modified time, in nanoseconds since 1970 |
| 53 | 4 × 4 | Raw strip: height, width, position in the file, size |
| 69 | 1 | Camera maker: 0 is Nikon, 1 is Fujifilm |
| 70 | 4 × 2 | Nikon: starting values for the first two pixels of even and odd rows. Fujifilm: bits per pixel, black level, 0, 0 |
| 78 | block | Original file name (UTF-8) |
| | block | Bytes of the raw strip that can't be recomputed. Nikon: its end, after the last full byte of Huffman data. Fujifilm: its header |
| | block | Everything outside the raw strip and the previews below, LZMA (`.lzma` format) |
| | block | Position and size of each preview in the original, 4 bytes each |
| | blocks | The previews, one block each, as Lepton |
| | block | Predictor weights, LZMA |
| | 8 blocks | Pixels, one block per horizontal strip: size of the arithmetic coded part (4 bytes), that part, then the plain bits |
| end − 32 | 32 | SHA-256 of everything above |

**Weights** hold, for green 1, green 2, blue and red in turn: 7 texture limits (8 bytes each), then 80 classes of weights (4 bytes each, 1.0 is stored as 16384). Each class has 12 weights for its own colour, 25 for each colour before it, and one constant to add.

**Strips:** the image is cut into 8 horizontal strips that don't depend on each other, so 8 processor cores can work at once. That costs about 0.1% in size. Strip *i* covers rows `H*i//8` to `H*(i+1)//8` of the half-size colour images, where `H` is half the image height.

The exact contexts and learning rates are in `core/src/pixel.rs`, in `code_plane`. They are part of the format: changing any of them needs a new format name.

## 8. Results, and what didn't help

Measured on 79 photos picked at random from a real library. Every one was restored and matched its original byte for byte. (Measured before the last speed-up of the coder, which made 18 test photos 0.03 points smaller on average.)

| Camera | ISO | Photos | Smaller by |
|---|---|---|---|
| Nikon (Z 8, Z f, Z 6) | up to 100 | 9 | 28.2% |
| | 101–400 | 18 | 23.9% |
| | 401–1600 | 16 | 17.2% |
| | 1601–6400 | 8 | 13.3% |
| | above 6400 | 4 | 12.4% |
| Fujifilm GFX100RF | up to 400 | 9 | 5.8% |
| | above 400 | 15 | 5.1% |

For the whole library, counting how many photos it has at each ISO, that gives:

| | Now | Compressed | Saved | Single photos |
|---|---|---|---|---|
| Nikon lossless NEF | 150.1 GB | about 116.7 GB | 22% | 11% to 37% |
| GFX100RF lossless RAF | 240.6 GB | about 227.2 GB | 5.6% | 4.5% to 6.9% |

**Speed** on an M1 Pro with 8 cores, with the test restore included:

| Camera | Compress | Restore |
|---|---|---|
| Z 8, 56 MB | 2.3 s | 1.1 s |
| Z f, 32 MB | 1.5 s | 0.7 s |
| GFX100RF, 113 MB | 4.6 s | 2.3 s |

Those times leave out the drive. For a whole library the drive often decides: 24 Z 8 photos (1.2 GB) took 50 s on the Mac's internal disk, and 103 s on an external drive connected at USB 2 speed (32 MB/s), where the processor spends much of its time waiting. Working on 3 photos at once was the best setting in both cases (`--jobs`).

**Ideas that were tested on this photo library and dropped:**

| Idea | Extra saving | Why so little |
|---|---|---|
| Subtracting the sensor's fixed pattern, learned from 48 photos | under 0.1% | Pixels differ by about 0.3% in sensitivity, far less than the noise |
| Predicting a photo from the one before it in a burst | 0.3% on average, 1.1% at best | The scene repeats, but the noise is new in every frame |
| Mixing three learned chances for each bit instead of averaging two | 0.12 points | The contexts already capture nearly everything that can be predicted |

The first two were estimated on small crops. All three run into the noise floor from section 5.

**What can't be compressed:** High Efficiency NEFs (HE and HE★). Nikon's method for those already throws detail away to make them small, and it's a different format. They're left as they are. The same goes for Fujifilm's X-Trans sensors (such as the X-Pro2), which have a different colour pattern, and for lossy or uncompressed RAFs.
