"""The `nefz` command."""

import argparse
import sys
import time
from pathlib import Path

from nefz.library import JOBS, Library, LibraryError, state


def _mb(n: float) -> str:
    return f"{n / 1e9:,.2f} GB" if n >= 1e9 else f"{n / 1e6:,.1f} MB"


def _report(found: dict[str, list[str]], kinds: tuple[str, ...]) -> None:
    for kind in kinds:
        for item in found[kind]:
            print(f"{kind:8} {item}")


def compress(args: argparse.Namespace) -> int:
    lib = Library(args.folder)
    _report(lib.scan(), ("moved", "missing", "damaged"))
    lib.clean_up()
    todo = [p for p in lib.photos() if p["has_raw"] and not p["note"]][: args.limit]
    before = after = failed = 0
    start = time.time()
    for n, (p, error) in enumerate(lib.compress_all(todo, args.delete, args.jobs), 1):
        left = (time.time() - start) / n * (len(todo) - n)
        head = f"[{n}/{len(todo)}, {left / 60:.0f} min left] {p['path']}"
        size = lib.photo(p["id"])["packed"]
        if error:
            failed += 1
            print(f"{head}  kept, not compressed: {error}", flush=True)
        elif size:
            before, after = before + p["size"], after + size
            print(f"{head}  {_mb(p['size'])} -> {_mb(size)}  {100 * (1 - size / p['size']):.1f}% smaller", flush=True)
        else:
            print(f"{head}  kept, saves less than 3%", flush=True)
    if before:
        print(f"\nSaved {_mb(before - after)} of {_mb(before)} ({100 * (1 - after / before):.1f}%).", end=" ")
        print("The originals were deleted." if args.delete else "Empty the Trash to get the space back.")
    skipped = [p for p in lib.photos() if p["has_raw"] and p["note"]]
    if skipped:
        print(f"{len(skipped)} left as they are. `nefz list` shows why.")
    return 1 if failed else 0


def restore(args: argparse.Namespace) -> int:
    failed = 0
    for file in args.files:
        file = Path(file).resolve()
        try:
            lib = Library.containing(file)
            lib.scan()
            rel = file.relative_to(lib.root).as_posix()
            print(f"restored {lib.restore(lib.photo(rel[:-5] if rel.lower().endswith('.nefz') else rel))}")
        except (LibraryError, ValueError, OSError) as e:
            failed += 1
            print(f"{file}: {e}", file=sys.stderr)
    return 1 if failed else 0


def check(args: argparse.Namespace) -> int:
    lib = Library(args.folder)
    found = lib.scan()
    if args.deep:
        packed = [p for p in lib.photos() if p["packed"]]
        for n, p in enumerate(packed, 1):
            print(f"\rtest-restoring {n}/{len(packed)}", end="", file=sys.stderr, flush=True)
            try:
                lib.verify(p)
            except (ValueError, OSError) as e:
                found["damaged"].append(f"{p['path']}.nefz: {e}")
        print(file=sys.stderr)
    _report(found, ("new", "changed", "moved", "missing", "damaged"))
    bad = len(found["missing"]) + len(found["damaged"])
    print(f"{len(lib.photos())} photos in the index, {bad} with a problem.")
    if args.forget and found["missing"]:
        print(f"Removed {lib.forget_missing()} missing photos from the index.")
    return 1 if bad else 0


def list_photos(args: argparse.Namespace) -> int:
    lib = Library(args.folder)
    lib.scan()
    before = after = 0
    for p in lib.photos():
        saved = f"{100 * (1 - p['packed'] / p['size']):.1f}%" if p["packed"] else ""
        print(f"{p['taken'] or '':19}  {state(p):11}  {_mb(p['size'] or 0):>10}  {saved:>6}  {p['path']}  {p['note'] or ''}".rstrip())
        if p["packed"]:
            before, after = before + p["size"], after + p["packed"]
    if before:
        print(f"\nCompressed photos: {_mb(before)} -> {_mb(after)}, {100 * (1 - after / before):.1f}% smaller.")
    return 0


def gallery(args: argparse.Namespace) -> int:
    from nefz.app import run  # loads the window toolkit, which the other commands don't need

    run(Library(args.folder))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="nefz", description="Lossless compression and a gallery for Nikon and Fujifilm raw photos.")
    sub = ap.add_subparsers(required=True, metavar="COMMAND")

    c = sub.add_parser("compress", help="compress the raw files in a folder, then move the originals to the Trash")
    c.add_argument("folder")
    c.add_argument("--delete", action="store_true", help="delete the originals for good instead")
    c.add_argument("--limit", type=int, metavar="N", help="stop after N photos")
    c.add_argument("--jobs", type=int, default=JOBS, metavar="N", help=f"photos to work on at once (default {JOBS})")
    c.set_defaults(run=compress)

    c = sub.add_parser("restore", help="put raw files back in their original folder")
    c.add_argument("files", nargs="+", metavar="FILE")
    c.set_defaults(run=restore)

    c = sub.add_parser("check", help="compare the index with the files on disk")
    c.add_argument("folder")
    c.add_argument("--deep", action="store_true", help="also test-restore every compressed photo")
    c.add_argument("--forget", action="store_true", help="drop missing photos from the index, with their flags")
    c.set_defaults(run=check)

    c = sub.add_parser("list", help="list photos, their state, and the space saved")
    c.add_argument("folder")
    c.set_defaults(run=list_photos)

    c = sub.add_parser("gallery", help="browse the photos in a window")
    c.add_argument("folder")
    c.set_defaults(run=gallery)

    args = ap.parse_args(argv)
    try:
        return args.run(args)
    except LibraryError as e:
        print(e, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nStopped. Run the same command again to continue.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
