"""What both test files share. They need the photos listed in `samples/README.md`."""

import hashlib
import shutil
from pathlib import Path

import pytest

from nefz import library
from nefz.library import Library

SAMPLES = Path(__file__).parent.parent / "samples"
GOOD = SAMPLES / "a.NEF"
NAMES = ("a.NEF", "a.JPG", "b.NEF", "c.NEF", "d.NEF", "e.NEF", "he.NEF", "fuji.RAF", "xtrans.RAF")
MISSING = [n for n in NAMES if not (SAMPLES / n).exists()]
needs_samples = pytest.mark.skipif(bool(MISSING), reason=f"not in samples/: {', '.join(MISSING)}")


def digest(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def only(lib: Library):
    (photo,) = lib.photos()
    return photo


@pytest.fixture(autouse=True)
def trash(monkeypatch, tmp_path_factory) -> Path:
    """A stand-in for the real Trash."""
    folder = tmp_path_factory.mktemp("trash")
    monkeypatch.setattr(library, "send2trash", lambda p: shutil.move(p, folder / Path(p).name))
    return folder


@pytest.fixture
def lib(tmp_path) -> Library:
    (tmp_path / "day 1").mkdir()
    for f in (GOOD, GOOD.with_suffix(".JPG")):
        shutil.copy2(f, tmp_path / "day 1")
    lib = Library(tmp_path)
    lib.scan()
    return lib
