"""The drive script: whatever interrupts it, every photo is either still there or comes back exactly."""

import random
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
from conftest import GOOD, SAMPLES, digest, needs_samples

sys.path.insert(0, str(Path(__file__).parent.parent))
import compress_drive as cd
from nefz.library import Library, archive_of, state

pytestmark = needs_samples
SCRIPT = Path(cd.__file__)
FILES = {
    "a/1.NEF": GOOD, "a/2.NEF": SAMPLES / "b.NEF", "a/3.NEF": SAMPLES / "c.NEF",
    "a/sub/4.NEF": SAMPLES / "d.NEF", "b/5.NEF": SAMPLES / "he.NEF", "b/6.NEF": SAMPLES / "e.NEF",
}  # fmt: skip
HIGH_EFFICIENCY = "b/5.NEF"


def held(drive: Path, name: str = "") -> list[Path]:
    """Originals in the queues: of one photo, or all."""
    return [p for p in (drive / ".nefz/queue").rglob("*") if p.is_file() and p.as_posix().endswith(name)]


@pytest.fixture
def drive(tmp_path, monkeypatch) -> Path:
    monkeypatch.setattr(cd, "LOGS", tmp_path / "logs")
    root = tmp_path / "drive"
    for name, source in FILES.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, root / name)
    (root / "a/1.JPG").write_bytes(GOOD.with_suffix(".JPG").read_bytes())
    return root


def run(drive: Path, *args: str) -> int:
    return cd.main([str(drive), "--yes", "--batch", "2", *args])


def assert_complete(drive: Path) -> None:
    """Everything is compressed, nothing is held, and all of it restores to the original bytes."""
    lib = Library(drive)
    lib.scan()
    assert not held(drive)
    assert digest(drive / "a/1.JPG") == digest(GOOD.with_suffix(".JPG"))
    for name, source in FILES.items():
        photo = lib.photo(name)
        assert state(photo) == ("unsupported" if name == HIGH_EFFICIENCY else "compressed")
        raw = drive / name if name == HIGH_EFFICIENCY else lib.restore(photo)
        assert digest(raw) == digest(source) and raw.stat().st_mtime_ns == source.stat().st_mtime_ns


def test_whole_drive(drive, tmp_path, capsys):
    assert run(drive, "--plan") == 0
    assert not list(drive.rglob("*.nefz/*.NEF")) and all((drive / n).exists() for n in FILES)
    assert run(drive) == 0
    out = capsys.readouterr().out
    assert out.count("RECHECK OK") == 4 and "ALL DONE" in out  # one per batch: a (2 + 1), a/sub, b
    hashes = (tmp_path / "logs/drive-originals.sha256").read_text().splitlines()
    assert sorted(hashes) == sorted(f"{digest(s)}  {n}" for n, s in FILES.items() if n != HIGH_EFFICIENCY)
    assert run(drive) == 0  # nothing left to do
    assert_complete(drive)
    assert run(drive) == 0 and (drive / "a/1.NEF").exists()  # photos restored for editing are left alone


def test_only_one_folder(drive):
    assert run(drive, "--folder", "a/") == 0
    assert not (drive / "a/1.NEF").exists() and (drive / "a/sub/4.NEF").exists() and (drive / "b/6.NEF").exists()


@pytest.mark.parametrize("sig", [signal.SIGKILL, signal.SIGINT, signal.SIGHUP])
def test_interrupted_and_continued(drive, sig):
    """Stop it 8 times at random moments, then let it finish. At each stop, every original exists somewhere or has an archive."""
    code = f"import sys, pathlib; sys.path.insert(0, {str(SCRIPT.parent)!r}); import compress_drive as cd; cd.LOGS = pathlib.Path({str(cd.LOGS)!r}); sys.exit(cd.main({[str(drive), '--yes', '--batch', '2']!r}))"
    stopped = 0
    for wait in [random.uniform(0.4, 5) for _ in range(8)] + [120]:
        p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.DEVNULL)
        try:
            p.wait(wait)
        except subprocess.TimeoutExpired:
            p.send_signal(sig)
            p.wait(60)
            stopped += 1
        for name, source in FILES.items():
            raw = drive / name
            assert raw.exists() or held(drive, "/" + name) or archive_of(raw).exists()
            assert all(digest(h) == digest(source) for h in held(drive, "/" + name))
        if p.returncode == 0:
            break
    assert stopped and p.returncode == 0
    assert_complete(drive)


def originals_all_exist(drive: Path) -> bool:
    return all(any(p.exists() and digest(p) == digest(s) for p in (drive / n, *held(drive, "/" + n))) for n, s in FILES.items())


def test_damaged_archive_puts_the_batch_back(drive, monkeypatch, capsys):
    real, bad = cd.Run.recheck, []

    def damage_then_recheck(self, batch):
        for path in self.photos_in(batch):
            archive = archive_of(self.lib.root / path)
            if archive.exists():
                data = bytearray(archive.read_bytes())
                data[len(data) // 2] ^= 1
                archive.write_bytes(data)
                bad.append(path)
        return real(self, batch)

    with monkeypatch.context() as m:
        m.setattr(cd.Run, "recheck", damage_then_recheck)
        assert run(drive) == 1
    assert "RECHECK FAILED" in capsys.readouterr().out and bad
    assert originals_all_exist(drive)
    for name in bad:  # back in place, and the bad compressed files are out of the way
        assert (drive / name).exists() and not archive_of(drive / name).exists()
    assert run(drive) == 0
    assert_complete(drive)


def test_killed_while_rejecting_a_bad_batch(drive, monkeypatch):
    """A batch that failed its recheck must never be released later, even if the run died before putting it back."""
    real = cd._core.restore

    class Lying:
        @staticmethod
        def restore(src, dst):
            real(src, dst)
            with Path(dst).open("ab") as f:
                f.write(b"x")

    with monkeypatch.context() as m:
        m.setattr(cd, "_core", Lying)
        m.setattr(cd.Run, "put_back", lambda *a: None)
        assert run(drive) == 1
    assert list((drive / ".nefz/queue/putback").iterdir()) and originals_all_exist(drive)
    assert run(drive) == 0
    assert_complete(drive)


def test_compression_goes_on_during_a_recheck(drive, monkeypatch):
    """The two queues overlap, and queue 1 waits once too many batches are waiting for their recheck."""
    monkeypatch.setattr(cd, "MAX_WAITING", 1)
    real, seen = cd.Run.recheck, []

    def slow(self, batch):
        end = time.time() + 30
        while not (waiting := [b for b in self.batches("recheck") if b != batch]) and len(seen) < 2 and time.time() < end:
            time.sleep(0.05)
        seen.append(len(waiting))
        return real(self, batch)

    monkeypatch.setattr(cd.Run, "recheck", slow)
    assert run(drive) == 0
    assert seen[0] >= 1 and max(seen) <= 2 and len(seen) == 4
    assert_complete(drive)


def test_wrong_restore_is_noticed(drive, monkeypatch, capsys):
    """Even if nefz itself claimed success, shasum and cmp would not."""
    real = cd._core.restore

    class Lying:
        @staticmethod
        def restore(src, dst):
            real(src, dst)
            data = bytearray(Path(dst).read_bytes())
            data[-1] ^= 1
            Path(dst).write_bytes(data)

    monkeypatch.setattr(cd, "_core", Lying)
    assert run(drive) == 1 and "RECHECK FAILED" in capsys.readouterr().out
    assert originals_all_exist(drive)


def test_full_drive_and_write_errors_stop_the_run(drive, monkeypatch, capsys):
    real = cd.shutil.disk_usage
    monkeypatch.setattr(cd.shutil, "disk_usage", lambda p: real(p)._replace(free=10**9))
    assert run(drive) == 1 and "free on the drive" in capsys.readouterr().out
    monkeypatch.setattr(cd.shutil, "disk_usage", real)

    def fail(self, photo, delete=False):
        raise OSError(5, "Input/output error")

    with monkeypatch.context() as m:
        m.setattr(Library, "compress", fail)
        assert run(drive) == 1 and "reported a problem" in capsys.readouterr().out
    assert all(digest(drive / n) == digest(s) for n, s in FILES.items())
    assert run(drive) == 0
    assert_complete(drive)


def test_rereads_come_from_the_disk(drive):
    """Reading a file again after forget_cached must be a real read, not macOS's copy in memory."""
    import ctypes
    import mmap

    f = drive / "a/1.NEF"
    libc = ctypes.CDLL(None)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_longlong]
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]

    def in_memory() -> float:
        size = f.stat().st_size
        with f.open("rb") as h:
            at = libc.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, h.fileno(), 0)
            pages = ctypes.create_string_buffer(-(-size // mmap.PAGESIZE))
            assert libc.mincore(at, size, pages) == 0
            libc.munmap(at, size)
        return sum(b & 1 for b in pages.raw) / len(pages.raw)

    f.read_bytes()
    time.sleep(0.1)
    assert in_memory() > 0.9
    cd.forget_cached(f)
    assert in_memory() < 0.1

