"""Safety tests: whatever goes wrong, a photo is never lost. They need the photos listed in `samples/README.md`."""

import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from conftest import GOOD, SAMPLES, digest, needs_samples, only
from nefz import _core, cli, library
from nefz.library import Library, LibraryError, archive_of, state

OTHER = SAMPLES / "b.NEF"
HIGH_EFFICIENCY = SAMPLES / "he.NEF"
FUJI = SAMPLES / "fuji.RAF"
X_TRANS = SAMPLES / "xtrans.RAF"
pytestmark = needs_samples


@pytest.fixture(scope="session")
def packed(tmp_path_factory) -> bytes:
    z = tmp_path_factory.mktemp("z") / "a.nefz"
    _core.compress(GOOD, z)
    return z.read_bytes()


def test_compress_then_restore(lib, trash):
    raw = lib.root / "day 1" / GOOD.name
    assert only(lib)["jpg"] == f"day 1/{GOOD.stem}.JPG" and only(lib)["taken"]
    assert cli.main(["compress", str(lib.root)]) == 0
    assert state(only(lib)) == "compressed" and not raw.exists()
    assert digest(trash / GOOD.name) == digest(GOOD)
    assert archive_of(raw).stat().st_size < 0.9 * GOOD.stat().st_size
    assert digest(raw.with_suffix(".JPG")) == digest(GOOD.with_suffix(".JPG"))
    assert cli.main(["compress", str(lib.root)]) == 0  # nothing left to do
    assert cli.main(["check", str(lib.root), "--deep"]) == 0

    assert cli.main(["restore", str(archive_of(raw))]) == 0
    assert digest(raw) == digest(GOOD) and raw.stat().st_mtime_ns == GOOD.stat().st_mtime_ns
    assert state(only(lib)) == "restored"
    written = archive_of(raw).stat().st_mtime_ns
    assert lib.compress(only(lib), delete=True)  # unchanged, so the archive is reused
    assert archive_of(raw).stat().st_mtime_ns == written and state(only(lib)) == "compressed" and not raw.exists()


def test_several_at_once_with_fuji(lib):
    for f in (OTHER, FUJI):
        shutil.copy2(f, lib.root)
    assert cli.main(["compress", str(lib.root), "--delete", "--jobs", "3"]) == 0
    assert {state(p) for p in lib.photos()} == {"compressed"}
    for f in (GOOD, OTHER, FUJI):
        (photo,) = (p for p in lib.photos() if p["path"].endswith(f.name))
        back = lib.restore(photo)
        assert digest(back) == digest(f) and back.stat().st_mtime_ns == f.stat().st_mtime_ns


def test_stopping_a_batch_starts_no_new_photos(lib):
    for n in range(4):
        shutil.copy2(OTHER, lib.root / f"{n}.NEF")
    lib.scan()
    stop = threading.Event()
    done = []
    for result in lib.compress_all(lib.photos(), delete=True, jobs=1, stop=stop):
        done.append(result)
        stop.set()
    assert len(done) < 3 and all(error is None for _, error in done)
    assert sorted(state(p) for p in lib.photos()) == ["compressed"] * len(done) + ["raw"] * (5 - len(done))


def test_finishing_a_batch_leaves_the_callers_stop_signal_alone(lib):
    stop = threading.Event()
    list(lib.compress_all(lib.photos(), delete=True, stop=stop))
    assert state(only(lib)) == "compressed" and not stop.is_set()


def test_photo_open_in_an_editor_is_not_compressed(lib):
    lib.in_use.add(only(lib)["id"])
    ((_, error),) = lib.compress_all(lib.photos(), delete=True)
    assert isinstance(error, LibraryError) and state(only(lib)) == "raw"


def test_edited_after_restore_is_compressed_again(lib):
    lib.compress(only(lib), delete=True)
    raw = lib.restore(only(lib))
    with raw.open("ab") as f:
        f.write(b"edit")
    assert lib.scan()["changed"] == [only(lib)["path"]]
    lib.compress(only(lib), delete=True)
    assert lib.restore(only(lib)).read_bytes() == GOOD.read_bytes() + b"edit"


def test_damaged_archive_next_to_its_nef_is_replaced(lib):
    lib.compress(only(lib), delete=True)
    z = archive_of(lib.restore(only(lib)))
    d = bytearray(z.read_bytes())
    d[len(d) // 2] ^= 1
    z.write_bytes(d)
    assert lib.compress(only(lib), delete=True)
    lib.verify(only(lib))


@pytest.mark.parametrize("at", [0, 10, 40, 50, 55, 60, 65, 70, 78, 82, 5000, 0.1, 0.5, 0.9, -1])
def test_any_flipped_byte_is_caught(packed, tmp_path, at):
    d = bytearray(packed)
    d[int(at * len(d)) if isinstance(at, float) else at] ^= 0x41
    (tmp_path / "a.nefz").write_bytes(d)
    with pytest.raises(ValueError):
        _core.restore(tmp_path / "a.nefz", tmp_path / "out.NEF")
    assert not (tmp_path / "out.NEF").exists()


@pytest.mark.parametrize("size", [0, 4, 60, 100, 100_000, -1])
def test_cut_off_archive_is_refused(packed, tmp_path, size):
    (tmp_path / "a.nefz").write_bytes(packed[:size])
    with pytest.raises(ValueError):
        _core.verify(tmp_path / "a.nefz")


def test_interrupted_before_the_archive_is_final(lib, monkeypatch):
    raw = lib.root / only(lib)["path"]
    with monkeypatch.context() as m:
        m.setattr(library, "_publish", lambda *_: (_ for _ in ()).throw(KeyboardInterrupt))
        assert cli.main(["compress", str(lib.root)]) == 130
    assert digest(raw) == digest(GOOD) and not archive_of(raw).exists() and not list(raw.parent.glob(".*"))
    assert cli.main(["compress", str(lib.root)]) == 0 and state(only(lib)) == "compressed"


def test_interrupted_before_the_nef_is_removed(lib, monkeypatch):
    raw = lib.root / only(lib)["path"]
    with monkeypatch.context() as m:
        m.setattr(library, "send2trash", lambda _: (_ for _ in ()).throw(OSError("no Trash on this drive")))
        assert cli.main(["compress", str(lib.root)]) == 1
    assert digest(raw) == digest(GOOD) and state(only(lib)) == "restored"
    assert cli.main(["compress", str(lib.root)]) == 0 and state(only(lib)) == "compressed"


@pytest.mark.skipif(os.name != "posix", reason="uses SIGKILL")
def test_killed_while_writing(lib):
    raw = lib.root / only(lib)["path"]
    run = subprocess.Popen([sys.executable, "-m", "nefz.cli", "compress", str(lib.root), "--delete"])
    while run.poll() is None and not list(raw.parent.glob(".*.partial")):
        time.sleep(0.001)
    run.send_signal(signal.SIGKILL)
    run.wait()
    (left,) = raw.parent.glob(".*.partial")
    assert digest(raw) == digest(GOOD) and not archive_of(raw).exists()
    os.utime(left, (0, 0))  # pretend it's from an earlier day
    assert cli.main(["compress", str(lib.root)]) == 0
    assert state(only(lib)) == "compressed" and not left.exists()


def test_nef_that_changes_meanwhile_is_kept(lib, monkeypatch):
    raw = lib.root / only(lib)["path"]
    real = library._publish

    def publish(tmp, dst):
        real(tmp, dst)
        raw.write_bytes(b"new content")

    monkeypatch.setattr(library, "_publish", publish)
    with pytest.raises(LibraryError):
        lib.compress(only(lib), delete=True)
    assert raw.read_bytes() == b"new content"


def test_restore_never_overwrites(lib):
    lib.compress(only(lib), delete=True)
    raw = lib.root / only(lib)["path"]
    raw.write_bytes(b"someone else's file")
    with pytest.raises(LibraryError):
        lib.restore(only(lib))
    assert raw.read_bytes() == b"someone else's file"
    with pytest.raises(OSError):
        _core.restore(archive_of(raw), raw)


def test_high_efficiency_and_junk_are_left_alone(lib):
    he, junk = lib.root / "he.NEF", lib.root / "junk.NEF"
    shutil.copy2(HIGH_EFFICIENCY, he)
    junk.write_bytes(b"II*\0not really a photo")
    shutil.copy2(X_TRANS, lib.root / "x.RAF")
    assert cli.main(["compress", str(lib.root), "--delete"]) == 0
    assert digest(lib.root / "x.RAF") == digest(X_TRANS) and state(lib.photo("x.RAF")) == "unsupported"
    assert digest(he) == digest(HIGH_EFFICIENCY) and junk.exists() and not archive_of(he).exists()
    assert state(lib.photo("he.NEF")) == state(lib.photo("junk.NEF")) == "unsupported"


def test_check_finds_moved_missing_changed(lib, capsys):
    shutil.copy2(OTHER, lib.root)
    lib.scan()
    first, other = lib.photo(f"day 1/{GOOD.name}"), lib.photo(OTHER.name)
    lib.update(first["id"], flag=1)
    lib.compress(first, delete=True)
    (lib.root / "day 2").mkdir()
    old = archive_of(lib.root / first["path"])
    old.rename(lib.root / "day 2" / old.name)
    with (lib.root / OTHER.name).open("ab") as f:
        f.write(b"x")
    found = lib.scan()
    assert found["moved"] == [f"day 1/{GOOD.name} -> day 2/{GOOD.name}"] and found["changed"] == [OTHER.name]
    assert lib.photo(f"day 2/{GOOD.name}")["flag"] == 1  # the flag moved along

    (lib.root / OTHER.name).unlink()
    assert cli.main(["check", str(lib.root)]) == 1 and f"missing  {OTHER.name}" in capsys.readouterr().out
    assert state(lib.photo(other["id"])) == "missing"
    cli.main(["check", str(lib.root), "--forget"])
    assert len(lib.photos()) == 1 and cli.main(["check", str(lib.root)]) == 0


def test_index_can_be_rebuilt(lib):
    lib.compress(only(lib), delete=True)
    before = dict(only(lib))
    lib.db.close()
    shutil.rmtree(lib.home)
    again = Library(lib.root)
    again.scan()
    assert dict(only(again)) == before


def test_hidden_and_lightroom_folders_are_skipped(lib):
    for d in (".hidden", "My.lrlibrary"):
        (lib.root / d).mkdir()
        shutil.copy2(GOOD, lib.root / d)
    assert not any(lib.scan().values()) and len(lib.photos()) == 1


def test_disconnected_drive_is_not_an_empty_one(tmp_path):
    with pytest.raises(LibraryError):
        Library(tmp_path / "gone")
