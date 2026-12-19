"""Compress a whole photo drive, folder by folder and batch by batch, and recheck a random sample before anything is deleted.

    uv run python compress_drive.py /Volumes/Photos --plan                only show what there is to do
    uv run python compress_drive.py /Volumes/Photos --folder 2026/Japan   only this folder
    uv run python compress_drive.py /Volumes/Photos                       everything

Two queues work at the same time, so the next batch is compressed while the previous one is rechecked:

  Queue 1, waiting for compression. Each original of a batch gets a second name in .nefz/queue/compress (a hard link, so
    it takes no space). nefz compresses each photo, test-restores it and compares all bytes, then removes the original
    from its folder. The batch then moves to queue 2.
  Queue 2, waiting for recheck. A random sample of the batch is read back from the disk itself, restored, and compared
    with the originals by macOS's own shasum and cmp. Only if the whole sample is identical are the batch's originals
    deleted. If not, all of them are put back and the script stops.

The queue folders are the checkpoint: whatever is in them isn't finished. After Ctrl-C, a crash, a power cut or an
unplugged drive, run the same command again and it continues from there.
"""

import argparse
import contextlib
import ctypes
import fcntl
import math
import mmap
import os
import queue
import random
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import defaultdict
from pathlib import Path

from nefz import _core
from nefz.library import JOBS, Library, LibraryError, archive_of

LOGS = Path(__file__).resolve().parent / "compress-logs"
SPARE = 3 << 30  # always leave this much of the drive free
MAX_WAITING = 3  # batches in queue 2 before compression waits, because their originals still take up space


class Stop(Exception):
    """The run can't go on. Nothing is lost: unfinished batches are still in the queue folders."""


def gb(n: float) -> str:
    return f"{n / 1e9:,.1f} GB" if n >= 1e9 else f"{n / 1e6:.0f} MB"


class Screen:
    """Log lines that scroll, above progress bars that stay. Everything logged also goes to a file."""

    def __init__(self, log: Path):
        self.file = log.open("a", buffering=1)
        self.lock = threading.RLock()
        self.live = sys.stdout.isatty()
        self.drawn = 0
        self.start = time.time()
        self.folders = self.folder_no = 0
        self.folder = ""
        self.total = self.done = self.worked = self.saved = 0  # bytes; `worked` only counts photos compressed in this run
        self.photos = self.compressed = self.rechecked = self.kept = 0
        self.in_folder = [0, 0]
        self.compressing, self.rechecking = [0, 0], [0, 0]  # photos of the batch being worked on
        self.to_compress = self.to_recheck = 0  # batches waiting
        self.step = ["", ""]
        if self.live:
            threading.Thread(target=self._tick, daemon=True).start()

    def _tick(self) -> None:
        while True:
            time.sleep(1)
            with self.lock:
                if self.live:
                    self.draw()

    @staticmethod
    def _bar(done: float, total: float, width: int = 24) -> str:
        part = min(1.0, done / total) if total else 0.0
        return "█" * int(part * width) + "░" * (width - int(part * width)) + f" {100 * part:5.1f}%"

    def _left(self) -> str:
        if self.done >= self.total:
            return "finishing the recheck"
        if self.worked < 200e6:
            return "estimating time left"
        minutes = int((time.time() - self.start) / self.worked * max(0, self.total - self.done) / 60)
        return f"about {minutes // 60} h {minutes % 60:02} min left" if minutes >= 60 else f"about {minutes + 1} min left"

    def draw(self, text: str = "") -> None:
        with self.lock:
            if not self.live:
                if text:
                    print(text, flush=True)
                return
            width = shutil.get_terminal_size().columns - 1
            up = f"\x1b[{self.drawn}F\x1b[J" if self.drawn else ""
            lines = []
            if self.folders:
                lines = [
                    "─" * min(width, 90),
                    f"Drive   {self._bar(self.done, self.total)}  {gb(self.done)} of {gb(self.total)}, {self._left()}",
                    f"Folder  {self._bar(*self.in_folder)}  {self.in_folder[0]} of {self.in_folder[1]} photos, {self.folder} ({self.folder_no}/{self.folders})",
                    f"Queue 1 {self._bar(*self.compressing)}  {self.step[0]}, {self.to_compress} batches waiting for compression",
                    f"Queue 2 {self._bar(*self.rechecking)}  {self.step[1]}, {self.to_recheck} batches waiting for recheck",
                    f"Saved {gb(self.saved)}   Compressed {self.compressed}   Rechecked {self.rechecked}, all identical   Kept as raw {self.kept}",
                ]
            sys.stdout.write(up + (text + "\n" if text else "") + "".join(line[:width] + "\n" for line in lines))
            sys.stdout.flush()
            self.drawn = len(lines)

    def close(self) -> None:
        with self.lock:
            self.draw()
            self.live = False  # from here on, normal printing

    def log(self, text: str) -> None:
        self.file.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {text}\n")
        self.draw(f"{time.strftime('%H:%M:%S')}  {text}")


def forget_cached(path: Path) -> None:
    """Make macOS drop its copy of a file in memory, so the next read really comes from the disk."""
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_longlong]
    libc.msync.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    ms_invalidate = 2
    with path.open("rb") as f:
        size = os.fstat(f.fileno()).st_size
        at = libc.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, f.fileno(), 0)
        if at in (None, ctypes.c_void_p(-1).value):
            raise OSError(ctypes.get_errno(), "mmap failed", str(path))
        failed = libc.msync(at, size, ms_invalidate)
        libc.munmap(at, size)
        if failed:
            raise OSError(ctypes.get_errno(), "msync failed", str(path))


def shasum(path: Path) -> str:
    return subprocess.run(["/usr/bin/shasum", "-a", "256", "-b", path], check=True, capture_output=True, text=True).stdout.split()[0].lstrip("\\")


class Run:
    def __init__(self, lib: Library, args: argparse.Namespace, screen: Screen):
        self.lib, self.args, self.screen = lib, args, screen
        self.home = lib.home / "queue"
        self.stop = threading.Event()
        self.waiting: queue.Queue[Path | None] = queue.Queue(MAX_WAITING)  # queue 2
        self.problem: Exception | None = None  # what stopped the recheck
        self.hashes = LOGS / f"{lib.root.name}-originals.sha256"  # kept on this computer, in shasum's own format

    # --- the queues on disk

    def batches(self, stage: str) -> list[Path]:
        """Unfinished batches: folders in .nefz/queue/compress, /recheck or /putback, oldest first."""
        home = self.home / stage
        return sorted(p for p in home.iterdir() if p.is_dir()) if home.is_dir() else []

    @staticmethod
    def photos_in(batch: Path) -> list[str]:
        return sorted(p.relative_to(batch).as_posix() for p in batch.rglob("*") if p.is_file())

    def move(self, batch: Path, stage: str) -> Path:
        target = self.home / stage / batch.name
        target.parent.mkdir(parents=True, exist_ok=True)
        os.rename(batch, target)
        return target

    def held(self) -> list[str]:
        return [p for stage in ("compress", "recheck", "putback") for b in self.batches(stage) for p in self.photos_in(b)]

    def folders(self) -> dict[str, list[tuple[str, int]]]:
        """Folders that still have raws to compress, smallest first, so a problem shows up early."""
        raws, archives, _ = self.lib.walk()
        held, found = set(self.held()), defaultdict(list)
        for path, stat in raws.items():
            if path not in archives and path not in held and "-nefz-trial/" not in path:
                found[Path(path).parent.as_posix()].append((path, stat.st_size))
        if self.args.folder is not None:
            wanted = Path(self.args.folder).as_posix()
            found = {k: v for k, v in found.items() if k == wanted}
        return dict(sorted(found.items(), key=lambda f: sum(size for _, size in f[1])))

    # --- running

    def go(self) -> None:
        self.lib.clean_up()
        for batch in self.batches("putback"):
            self.put_back(batch, "found from the last run")
        worker = threading.Thread(target=self.recheck_queue)
        worker.start()
        try:
            self.compress_queue()
        except BaseException:
            self.stop.set()
            raise
        finally:
            self.enqueue(None)
            worker.join()
        for batch in self.batches("putback"):
            self.put_back(batch, str(self.problem))
        if self.problem:
            raise self.problem

    def enqueue(self, batch: Path | None) -> None:
        """Add a batch to queue 2, waiting while it's full. After a stop, it stays on disk for the next run."""
        while not self.stop.is_set():
            with contextlib.suppress(queue.Full):
                self.waiting.put(batch, timeout=0.5)
                return

    def compress_queue(self) -> None:
        screen = self.screen
        recheck, unfinished = self.batches("recheck"), self.batches("compress")
        folders = self.folders()
        size = self.args.batch
        screen.folders = len(folders)
        screen.to_compress = len(unfinished) + sum(math.ceil(len(p) / size) for p in folders.values())
        screen.to_recheck = len(recheck)
        screen.total = sum(s for photos in folders.values() for _, s in photos) + sum((b / p).stat().st_size for b in unfinished for p in self.photos_in(b))
        screen.start = time.time()
        if recheck or unfinished:
            screen.log(f"Continuing: {len(recheck)} batches waiting for recheck, {len(unfinished)} partly compressed")
        for batch in recheck:
            self.enqueue(batch)
        for batch in unfinished:
            paths = self.photos_in(batch)
            for folder in sorted({Path(p).parent.as_posix() for p in paths}):
                self.lib.scan(folder)
            screen.folder, screen.in_folder = Path(paths[0]).parent.as_posix() if paths else "", [0, len(paths)]
            screen.to_compress -= 1
            self.compress(batch, paths)
        for number, (folder, photos) in enumerate(folders.items(), 1):
            if self.stop.is_set():
                return
            self.one_folder(number, folder, photos)
        screen.step[0] = "stopped" if self.stop.is_set() else "finished"

    def one_folder(self, number: int, folder: str, photos: list[tuple[str, int]]) -> None:
        screen, size = self.screen, self.args.batch
        screen.folder_no, screen.folder, screen.step[0] = number, folder, "reading photo details"
        screen.in_folder, screen.compressing = [0, len(photos)], [0, 1]
        screen.log(f"Folder {number}/{screen.folders}: {folder}, {len(photos)} raws, {gb(sum(s for _, s in photos))}")
        self.lib.scan(folder)
        todo, reasons = [], defaultdict(int)
        for path, n in photos:
            photo = self.lib.photo(path)
            if photo["note"]:
                reasons[photo["note"]] += 1
                screen.kept += 1
                screen.in_folder[0] += 1
                screen.done += n
            else:
                todo.append(path)
        for reason, n in reasons.items():
            screen.log(f"  {n} stay as they are: {reason}")
        screen.to_compress -= math.ceil(len(photos) / size) - math.ceil(len(todo) / size)
        for at in range(0, len(todo), size):
            if self.stop.is_set():
                return
            paths = todo[at : at + size]
            screen.to_compress -= 1
            self.compress(self.home / "compress" / str(time.time_ns()), paths)

    # --- queue 1

    def compress(self, batch: Path, paths: list[str]) -> None:
        lib, screen = self.lib, self.screen
        need = SPARE + sum((lib.root / p if (lib.root / p).exists() else batch / p).stat().st_size for p in paths)
        while (free := shutil.disk_usage(lib.root).free) < need:
            if not self.batches("recheck"):  # nothing left that will free up space
                raise Stop(f"Only {gb(free)} free on the drive, and the next batch needs {gb(need)}.")
            screen.step[0] = "waiting for queue 2 to free up space"
            if self.stop.wait(0.5):
                return
        screen.step[0], screen.compressing = "compressing", [0, len(paths)]
        for path in paths:
            raw, held = lib.root / path, batch / path
            if not held.exists():
                held.parent.mkdir(parents=True, exist_ok=True)
                os.link(raw, held)
            elif not raw.exists() and not archive_of(raw).exists():
                os.link(held, raw)  # can't normally happen, but then the original belongs back in its place
                lib.update(lib.photo(path)["id"], has_raw=1)

        todo = [lib.photo(p) for p in paths if (lib.root / p).exists()]
        screen.compressing[0] = len(paths) - len(todo)
        broken = None
        for photo, error in lib.compress_all(todo, delete=True, jobs=self.args.jobs, stop=self.stop):
            screen.compressing[0] += 1
            screen.in_folder[0] += 1
            screen.done += photo["size"]
            screen.worked += photo["size"]
            packed = lib.photo(photo["id"])["packed"]
            if error:
                screen.kept += 1
                screen.log(f"  KEPT   {photo['path']}: {error}")
                if isinstance(error, OSError):  # the drive is full, failing or gone: trying the next photo won't help
                    broken = error
                    self.stop.set()
            elif packed:
                screen.compressed += 1
                screen.saved += photo["size"] - packed
                screen.log(f"  {photo['path']}  {photo['size'] / 1e6:.1f} -> {packed / 1e6:.1f} MB, {100 * (1 - packed / photo['size']):.1f}% smaller")
            else:
                screen.kept += 1
                screen.log(f"  kept   {photo['path']}: saves less than 3%")
        if broken:
            raise Stop(f"The drive reported a problem: {broken}")
        if self.stop.is_set():
            return  # stays in queue 1 on disk, and is finished by the next run
        batch = self.move(batch, "recheck")
        screen.to_recheck += 1
        screen.step[0] = "waiting for room in queue 2"
        self.enqueue(batch)

    # --- queue 2

    def recheck_queue(self) -> None:
        screen = self.screen
        while not self.stop.is_set():
            screen.step[1], screen.rechecking = "idle", [0, 0]
            try:
                batch = self.waiting.get(timeout=0.5)
            except queue.Empty:
                continue
            if batch is None:
                screen.step[1] = "finished"
                return
            screen.to_recheck -= 1
            try:
                if self.recheck(batch):
                    self.release(batch)
            except Exception as e:  # the main thread reports it
                self.problem = e
                self.stop.set()

    def recheck(self, batch: Path) -> bool:
        """Compare a random sample with the originals. False if the script was told to stop before the end."""
        lib, screen = self.lib, self.screen
        packed = [p for p in self.photos_in(batch) if not (lib.root / p).exists()]
        sample = random.SystemRandom().sample(packed, math.ceil(len(packed) * self.args.recheck / 100))
        screen.step[1], screen.rechecking = f"rechecking {len(sample)} of {len(packed)} photos, picked at random", [0, len(sample)]
        for path in sample:
            if self.stop.is_set():
                return False
            archive, original = archive_of(lib.root / path), batch / path
            with tempfile.TemporaryDirectory() as tmp:
                restored = Path(tmp) / "restored"
                try:
                    forget_cached(archive)
                    _core.restore(archive, restored)
                except ValueError as e:
                    self.reject(batch, f"{path}: {e}")
                want, got = shasum(original), shasum(restored)
                same = subprocess.run(["/usr/bin/cmp", "-s", original, restored]).returncode == 0
            if not same or want != got or want != lib.photo(path)["sha256"]:
                self.reject(batch, f"{path}: original {want}, restored {got}")
            screen.rechecked += 1
            screen.rechecking[0] += 1
            screen.log(f"  RECHECK OK  {path}  sha256 {want}")
        return True

    def release(self, batch: Path) -> None:
        """The batch is good: note the originals' hashes, then delete the originals."""
        lib, paths, done = self.lib, self.photos_in(batch), []
        self.screen.step[1] = "deleting the originals"
        for path in paths:
            raw, photo = lib.root / path, lib.photo(path)
            if raw.exists():
                if not raw.samefile(batch / path):
                    raise Stop(f"{path} was replaced while the script ran. Its original is in {batch / path}.")
            elif not photo["packed"] or archive_of(raw).stat().st_size != photo["packed"]:
                raise Stop(f"{path} has no complete compressed file. Its original is in {batch / path}.")
            else:
                done.append(photo)
        with self.hashes.open("a") as f:
            f.writelines(f"{p['sha256']}  {p['path']}\n" for p in done)
            f.flush()
            os.fsync(f.fileno())
        size = sum(p["size"] for p in done)
        for path in paths:
            (batch / path).unlink()
        shutil.rmtree(batch)  # only empty folders are left
        self.screen.log(f"  BATCH OK  {len(done)} originals deleted, {gb(size)}")

    def reject(self, batch: Path, why: str) -> None:
        """Mark the batch as bad first, so that even after a crash right now it's put back and never released."""
        self.move(batch, "putback")
        raise Stop(f"RECHECK FAILED. {why}. The originals of this batch are back in their folders.")

    def put_back(self, batch: Path, why: str) -> None:
        failed, paths = self.lib.home / "failed" / batch.name, self.photos_in(batch)
        for path in paths:
            raw, held = self.lib.root / path, batch / path
            if not raw.exists():
                os.link(held, raw)
            if archive_of(raw).exists():
                (failed / path).parent.mkdir(parents=True, exist_ok=True)
                os.replace(archive_of(raw), archive_of(failed / path))
            held.unlink()
        shutil.rmtree(batch)
        for folder in {Path(p).parent.as_posix() for p in paths}:
            self.lib.scan(folder)
        self.screen.log(f"Put {len(paths)} originals back in their folders ({why}). Their compressed files are in {failed}.")


def percent(text: str) -> float:
    value = float(text)
    if not 0 < value <= 100:
        raise argparse.ArgumentTypeError("must be above 0 and at most 100")
    return value


def count(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Compress a photo drive folder by folder, with random rechecks. Stop and continue at any time.")
    ap.add_argument("drive", help="for example /Volumes/Photos")
    ap.add_argument("--folder", help="only this folder, without its subfolders, for example 2026/Japan")
    ap.add_argument("--batch", type=count, default=50, help="photos per batch (default 50)")
    ap.add_argument("--recheck", type=percent, default=5, help="percent of each batch to recheck, rounded up (default 5)")
    ap.add_argument("--jobs", type=count, default=JOBS, help=f"photos to compress at once (default {JOBS})")
    ap.add_argument("--plan", action="store_true", help="only show what there is to do")
    ap.add_argument("--yes", action="store_true", help="start without asking")
    args = ap.parse_args(argv)

    root = Path(args.drive).resolve()
    try:
        lib = Library(root)
    except LibraryError as e:
        print(e)
        return 1
    with (lib.home / "drive.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("This script is already running on this drive.")
            return 1
        LOGS.mkdir(exist_ok=True)
        log = LOGS / f"{time.strftime('%Y%m%d-%H%M%S')}.log"
        run = Run(lib, args, Screen(log))
        folders, held = run.folders(), run.held()
        for folder, photos in folders.items():
            print(f"{len(photos):6} raws {gb(sum(s for _, s in photos)):>10}   {folder}")
        print(f"{sum(map(len, folders.values())):6} raws {gb(sum(s for f in folders.values() for _, s in f)):>10}   in {len(folders)} folders still to do")
        if held:
            print(f"{len(held):6} photos in unfinished batches, originals still there")
        if args.plan or not (folders or held):
            return 0
        if not args.yes:
            print(f"\nOriginals are deleted for good, batch by batch, after a random {args.recheck:g}% recheck. Have a second copy of the drive first.")
            if input("Type yes to start: ").strip().lower() != "yes":
                print("Nothing was changed.")
                return 1
        return work(run, log)


def work(run: Run, log: Path) -> int:
    screen = run.screen

    def ask_to_stop(*_: object) -> None:
        if not run.stop.is_set():
            run.stop.set()
            # not from here: a signal can arrive in the middle of drawing
            threading.Thread(target=screen.log, args=("Stopping after the photos being worked on. Please wait.",)).start()

    old = {s: signal.signal(s, ask_to_stop) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    awake = subprocess.Popen(["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())])
    try:
        run.go()
        if run.stop.is_set():
            screen.log("Stopped. Run the same command to continue.")
            code = 130
        else:
            screen.log(f"ALL DONE. {screen.compressed} compressed, {gb(screen.saved)} saved, {screen.rechecked} rechecked, {screen.kept} kept as raw.")
            code = 0
    except Stop as e:
        screen.log(f"STOPPED: {e}")
        code = 1
    except Exception as e:  # whatever it is, say so in the log; unfinished work is still held
        screen.log(f"STOPPED by an unexpected problem: {type(e).__name__}: {e}. Originals of unfinished batches are in {run.home}.")
        code = 1
    finally:
        screen.close()
        awake.terminate()
        for s, handler in old.items():
            signal.signal(s, handler)
    print(f"Log: {log}")
    return code


if __name__ == "__main__":
    sys.exit(main())
