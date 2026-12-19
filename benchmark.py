"""Measure how much smaller your own raw photos get, and how fast. The photos are only read: all output goes to a temporary folder.

    uv run python benchmark.py PHOTO_OR_FOLDER ...                 20 random raws from these
    uv run python benchmark.py ~/Pictures --sample 100 --seed 7    another random 100
"""

import argparse
import hashlib
import random
import sys
import tempfile
import time
from pathlib import Path

from nefz import _core
from nefz.library import RAW


def main() -> int:
    ap = argparse.ArgumentParser(description="Compress and restore a sample of raw photos, and compare every byte.")
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("--sample", type=int, default=20, metavar="N", help="how many photos, picked at random (default 20)")
    ap.add_argument("--seed", type=int, default=0, help="the same seed picks the same photos")
    args = ap.parse_args()
    found = {f for p in args.paths for f in (p.rglob("*") if p.is_dir() else [p]) if f.suffix.lower() in RAW and f.is_file()}
    photos = sorted(f for f in found if not f.name.startswith("."))
    random.Random(args.seed).shuffle(photos)

    before = after = packing = unpacking = tested = bad = skipped = 0
    print(f"{'camera':24}{'ISO':>7}{'MB':>8}{'smaller':>9}{'compress':>10}{'restore':>9}  same bytes")
    with tempfile.TemporaryDirectory() as tmp:
        z, back = Path(tmp) / "x.nefz", Path(tmp) / "x.raw"
        for f in photos:
            if tested == args.sample:
                break
            try:
                info = _core.info(f)
                if info.unsupported:
                    skipped += 1
                    continue
                original = f.read_bytes()  # also puts the file in memory, so a slow drive isn't measured
                t0 = time.perf_counter()
                size, _ = _core.compress(f, z)
                t1 = time.perf_counter()
                _core.restore(z, back)
                t2 = time.perf_counter()
            except ValueError as e:  # not a raw this program knows, or a damaged one
                skipped += 1
                print(f"skipped {f.name}: {e}", file=sys.stderr)
                z.unlink(missing_ok=True)
                continue
            # hashlib, so the check doesn't rely on the code being tested
            same = hashlib.sha256(back.read_bytes()).digest() == hashlib.sha256(original).digest()
            z.unlink()
            back.unlink()
            tested, bad = tested + 1, bad + (not same)
            before, after = before + len(original), after + size
            packing, unpacking = packing + t1 - t0, unpacking + t2 - t1
            print(f"{info.model:24}{info.iso:7}{len(original) / 1e6:8.1f}{1 - size / len(original):9.1%}{t1 - t0:8.2f} s{t2 - t1:7.2f} s  {'yes' if same else 'NO'}")
    if not tested:
        print("No raw photos found that can be compressed.")
        return 1
    print(f"\n{tested} photos, {before / 1e6:,.0f} -> {after / 1e6:,.0f} MB: {1 - after / before:.1%} smaller. {skipped} skipped, {bad} not identical.")
    print(f"Compress {before / 1e6 / packing:.0f} MB/s (with the test restore), restore {before / 1e6 / unpacking:.0f} MB/s.")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
