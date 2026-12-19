"""A folder of photos and its index: compress, restore, and check that index and disk agree.

The index is `FOLDER/.nefz/index.sqlite`. Apart from flags, it can always be rebuilt from the files.
"""

import contextlib
import os
import secrets
import sqlite3
import threading
import time
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from send2trash import send2trash

from nefz import _core

SCHEMA = """CREATE TABLE IF NOT EXISTS photos (
    id INTEGER PRIMARY KEY,
    path TEXT NOT NULL UNIQUE,  -- of the raw file, relative to the folder, whether or not it's there right now
    jpg TEXT,                   -- the JPEG shot with it
    taken TEXT, model TEXT, iso INTEGER,
    size INTEGER, mtime_ns INTEGER,  -- of the raw file
    has_raw INTEGER NOT NULL,   -- 1 if the raw file is on disk
    packed INTEGER,             -- size of the .nefz, if there is one
    sha256 TEXT,                -- of the raw file, known once it has been compressed
    note TEXT,                  -- why it can't be compressed
    flag INTEGER NOT NULL DEFAULT 0  -- 1 pick, -1 reject
)"""
RAW = (".nef", ".raf")
MIN_SAVING = 0.03
JOBS = 3  # photos at once; each one already uses several cores, so more didn't help, and 3 need about 2.3 GB of memory


class LibraryError(Exception):
    """Something the user needs to decide about. No photo was changed."""


def archive_of(raw: Path) -> Path:
    return raw.with_name(raw.name + ".nefz")


def state(photo: sqlite3.Row) -> str:
    if photo["packed"]:
        return "restored" if photo["has_raw"] else "compressed"
    return "missing" if not photo["has_raw"] else "unsupported" if photo["note"] else "raw"


def _publish(tmp: Path, dst: Path) -> None:
    """Give a finished temporary file its real name, and make sure that survives a power cut."""
    os.replace(tmp, dst)
    if os.name == "posix":
        fd = os.open(dst.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _temp(dst: Path) -> Path:
    # unique, so two runs on the same folder can never mix up their files
    return dst.with_name(f".{dst.name}.{secrets.token_hex(4)}.partial")


class Library:
    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        if not self.root.is_dir():
            raise LibraryError(f"{self.root} isn't there. Is the drive connected?")
        self.home = self.root / ".nefz"
        self.home.mkdir(exist_ok=True)
        self.lock = threading.RLock()  # the gallery uses one Library from several threads
        self.working: set[int] = set()  # photos being compressed or restored right now
        self.in_use: set[int] = set()  # photos opened in an editor, so their raw file must stay
        self.db = sqlite3.connect(self.home / "index.sqlite", check_same_thread=False, timeout=30)
        self.db.row_factory = sqlite3.Row
        self.db.execute(SCHEMA)

    @classmethod
    def containing(cls, path: Path) -> "Library":
        """The library a file belongs to."""
        for folder in Path(path).resolve().parents:
            if (folder / ".nefz" / "index.sqlite").is_file():
                return cls(folder)
        raise LibraryError(f"{path} isn't in a folder that has been compressed with nefz.")

    def photos(self) -> list[sqlite3.Row]:
        with self.lock:
            return self.db.execute("SELECT * FROM photos ORDER BY taken, path").fetchall()

    def photo(self, key: int | str) -> sqlite3.Row:
        """Look a photo up by id or by relative path."""
        with self.lock:
            row = self.db.execute(f"SELECT * FROM photos WHERE {'id' if isinstance(key, int) else 'path'} = ?", (key,)).fetchone()
        if row is None:
            raise LibraryError(f"{key} isn't in the index.")
        return row

    def update(self, photo_id: int, **values: object) -> None:
        with self.lock, self.db:
            self.db.execute(f"UPDATE photos SET {', '.join(f'{k} = ?' for k in values)} WHERE id = ?", (*values.values(), photo_id))

    # --- keeping the index in step with the disk

    def walk(self) -> tuple[dict[str, os.stat_result], dict[str, os.stat_result], dict[str, str]]:
        """Raw files and archives by the raw file's relative path, and JPEGs by relative path without extension (lower case)."""
        raws, archives, jpgs = {}, {}, {}

        def fail(e: OSError) -> None:  # an unreadable folder must not look like deleted photos
            raise LibraryError(f"Can't read {e.filename}: {e.strerror}") from e

        for folder, dirs, files in os.walk(self.root, onerror=fail):
            # Lightroom manages the files inside its own library
            dirs[:] = [d for d in dirs if not d.startswith(".") and not d.endswith(".lrlibrary")]
            for name in files:
                if name.startswith("."):
                    continue
                path = Path(folder, name)
                rel, low = path.relative_to(self.root).as_posix(), name.lower()
                if low.endswith(RAW):
                    raws[rel] = path.stat()
                elif low.endswith(tuple(e + ".nefz" for e in RAW)):
                    archives[rel[:-5]] = path.stat()
                elif low.endswith((".jpg", ".jpeg")):
                    jpgs[os.path.splitext(rel)[0].lower()] = rel
        return raws, archives, jpgs

    def scan(self, folder: str | None = None) -> dict[str, list[str]]:
        """Update the index from the disk. Returns what differed: new, changed, moved, missing, damaged.

        `folder`: only look at the photos directly inside this folder, relative to the library ("." is the library itself).
        """

        def wanted(path: str) -> bool:
            return folder is None or Path(path).parent.as_posix() == folder

        raws, archives, jpgs = self.walk()
        raws, archives = ({k: v for k, v in d.items() if wanted(k)} for d in (raws, archives))
        found: dict[str, list[str]] = {k: [] for k in ("new", "changed", "moved", "missing", "damaged")}
        with self.lock, self.db:
            known = {p["path"]: p for p in self.photos() if wanted(p["path"])}
            gone = {path: p for path, p in known.items() if path not in raws and path not in archives}
            for path in sorted(raws.keys() | archives.keys()):
                raw, packed, old = raws.get(path), archives.get(path), known.get(path)
                row = {
                    "path": path,
                    "jpg": jpgs.get(os.path.splitext(path)[0].lower()),
                    "has_raw": int(raw is not None),
                    "packed": packed.st_size if packed else None,
                }
                same_raw = old and (not raw or (raw.st_size, raw.st_mtime_ns) == (old["size"], old["mtime_ns"]))
                if not same_raw or row["packed"] != (old["packed"] or row["packed"]) or (packed and not old["sha256"]):
                    file = self.root / path
                    try:
                        info = _core.info(archive_of(file) if packed else file)
                    except (ValueError, OSError) as e:
                        found["damaged"].append(f"{path}: {e}")
                        if packed and not raw:
                            continue  # nothing reliable to record
                        row |= {"note": f"damaged: {e}", "size": raw.st_size, "mtime_ns": raw.st_mtime_ns}
                    else:
                        name, size, mtime, sha = info.original or (None, raw and raw.st_size, raw and raw.st_mtime_ns, None)
                        if raw and packed and (raw.st_size, raw.st_mtime_ns) != (size, mtime):
                            found["changed"].append(path)  # edited since it was restored
                        elif old:
                            found["changed"].append(path)
                        day, _, clock = info.date.partition(" ")
                        row |= {
                            "taken": f"{day.replace(':', '-')} {clock}".strip()
                            or time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(mtime / 1e9)),
                            "model": info.model, "iso": info.iso, "note": info.unsupported,
                            "size": size, "mtime_ns": mtime, "sha256": sha,
                        }  # fmt: skip
                if not old:
                    moved = next((g for g in gone.values() if self._same(g, row)), None)
                    if moved:
                        del gone[moved["path"]]
                        found["moved"].append(f"{moved['path']} -> {path}")
                        old = moved
                    else:
                        found["new"].append(path)
                if old:
                    self.update(old["id"], **row)
                else:
                    self.db.execute(f"INSERT INTO photos ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})", tuple(row.values()))
            for path, p in gone.items():
                found["missing"].append(path)
                self.update(p["id"], has_raw=0, packed=None)
        return found

    @staticmethod
    def _same(gone: sqlite3.Row, row: dict) -> bool:
        """Is this new file a photo that disappeared from somewhere else?"""
        if gone["sha256"] and row.get("sha256"):
            return gone["sha256"] == row["sha256"]
        return (Path(gone["path"]).name, gone["size"], gone["mtime_ns"]) == (Path(row["path"]).name, row.get("size"), row.get("mtime_ns"))

    def forget_missing(self) -> int:
        with self.lock, self.db:
            return self.db.execute("DELETE FROM photos WHERE has_raw = 0 AND packed IS NULL").rowcount

    def verify(self, photo: sqlite3.Row) -> None:
        """Test-restore an archive in memory. Raises if it's damaged."""
        _core.verify(archive_of(self.root / photo["path"]))

    # --- compress and restore

    @contextlib.contextmanager
    def _claim(self, photo: sqlite3.Row) -> Iterator[None]:
        with self.lock:
            if photo["id"] in self.working:
                raise LibraryError(f"{photo['path']} is being worked on. Try again in a few seconds.")
            self.working.add(photo["id"])
        try:
            yield
        finally:
            with self.lock:
                self.working.discard(photo["id"])

    @staticmethod
    def _held_by(packed: Path, raw: Path) -> str | None:
        """The raw file's SHA-256 if this archive exists, is intact, and restores to exactly this file."""
        try:
            sha = _core.sha256(raw)
            if not packed.exists() or _core.info(packed).original[3] != sha:
                return None
            _core.verify(packed)
            return sha
        except ValueError:
            return None

    def clean_up(self) -> None:
        """Remove half-written files left by a run that was killed. An hour old, so never one still being written."""
        for tmp in self.root.rglob(".*.partial"):
            if tmp.name.lower().endswith((*RAW, ".nefz"), 0, -len(".12345678.partial")) and time.time() - tmp.stat().st_mtime > 3600:
                tmp.unlink()

    def compress(self, photo: sqlite3.Row, delete: bool = False) -> bool:
        """Replace a raw file by its .nefz; the raw goes to the Trash, or is deleted. Returns False if it's not worth it.

        The raw is only removed at the very end, once a .nefz that restores to exactly the same bytes has its final name.
        """
        with self._claim(photo):
            if photo["id"] in self.in_use:
                raise LibraryError(f"{photo['path']} is open in an editor.")
            return self._compress(photo, delete)

    def _compress(self, photo: sqlite3.Row, delete: bool) -> bool:
        raw = self.root / photo["path"]
        packed = archive_of(raw)
        before = raw.stat()
        sha = self._held_by(packed, raw)
        if sha:
            size = packed.stat().st_size
        else:
            tmp = _temp(packed)
            try:
                size, sha = _core.compress(raw, tmp)  # includes the test restore
                if size > before.st_size * (1 - MIN_SAVING):
                    self.update(photo["id"], note="saves less than 3%")
                    return False
                _publish(tmp, packed)
            finally:
                tmp.unlink(missing_ok=True)
        self.update(photo["id"], packed=size, sha256=sha, size=before.st_size, mtime_ns=before.st_mtime_ns)
        after = raw.stat()
        if (after.st_size, after.st_mtime_ns) != (before.st_size, before.st_mtime_ns):
            raise LibraryError(f"{photo['path']} changed while it was being compressed, so it was kept.")
        if delete:
            raw.unlink()
        else:
            send2trash(raw)
        self.update(photo["id"], has_raw=0)
        return True

    def compress_all(
        self, photos: Iterable[sqlite3.Row], delete: bool = False, jobs: int = JOBS, stop: threading.Event | None = None
    ) -> Iterator[tuple[sqlite3.Row, Exception | None]]:
        """Compress several photos at once. Yields each photo when it's done, with what went wrong if it was kept.

        Setting `stop` (or leaving the loop) finishes the photos being worked on and starts no new ones.
        """
        left = threading.Event()  # not `stop`: that one belongs to the caller, who may have more to do

        def one(photo: sqlite3.Row) -> tuple[sqlite3.Row, Exception | None] | None:
            if left.is_set() or (stop and stop.is_set()):
                return None
            try:
                self.compress(photo, delete)
            except (LibraryError, ValueError, OSError) as e:
                return photo, e
            return photo, None

        with ThreadPoolExecutor(jobs) as pool:
            try:
                for done in as_completed([pool.submit(one, p) for p in photos]):
                    if result := done.result():
                        yield result
            finally:
                left.set()

    def restore(self, photo: sqlite3.Row) -> Path:
        """Put the raw file back in its folder, with its original date. The .nefz stays, so freeing the space again is quick."""
        with self._claim(photo):
            return self._restore(photo)

    def _restore(self, photo: sqlite3.Row) -> Path:
        raw = self.root / photo["path"]
        packed = archive_of(raw)
        if raw.exists():
            if packed.exists() and _core.info(packed).original[3] != _core.sha256(raw):
                raise LibraryError(f"{photo['path']} already exists and is different from the compressed one. Nothing was changed.")
        else:
            tmp = _temp(raw)
            try:
                mtime = _core.restore(packed, tmp)
                os.utime(tmp, ns=(mtime, mtime))
                if raw.exists():
                    raise LibraryError(f"{photo['path']} appeared while restoring. Nothing was changed.")
                _publish(tmp, raw)
            finally:
                tmp.unlink(missing_ok=True)
        self.update(photo["id"], has_raw=1)
        return raw
