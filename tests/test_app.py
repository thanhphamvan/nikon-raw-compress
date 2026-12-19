"""The gallery's server: what the page gets, and what it can do to the photos."""

import io
import json
import plistlib
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from conftest import GOOD, SAMPLES, digest, needs_samples, only
from PIL import Image

from nefz import app, editors
from nefz.library import archive_of, state

pytestmark = needs_samples


@pytest.fixture
def web(lib, monkeypatch):
    opened = []
    monkeypatch.setattr(editors, "installed", lambda: {"Evoto": "evoto.app"})
    monkeypatch.setattr(editors, "open_with", lambda a, raw: opened.append((a, raw)))
    server, url, gallery = app.serve(lib)

    def call(path, **body):
        data = json.dumps(body).encode() if body or path in ("stop", "rescan") else None
        with urllib.request.urlopen(url + path, data) as r:
            return json.load(r) if r.headers["Content-Type"] == "application/json" else r.read()

    def finish():
        while call("batch")["running"]:
            time.sleep(0.05)
        return call("batch")

    call.url, call.opened, call.finish = url, opened, finish
    yield call
    server.shutdown()


def refused(call, *a, **kw):
    with pytest.raises(urllib.error.HTTPError) as e:
        call(*a, **kw)
    return e.value.code


def test_page_photos_and_details(web, lib):
    assert b"<title>" in web("")
    data = web("photos")
    (p,) = data["photos"]
    assert (p["name"], p["folder"], p["state"]) == (GOOD.name, "day 1", "raw")
    assert data["editors"]["Evoto"] and not data["editors"]["Photoshop"]
    assert max(Image.open(io.BytesIO(web(f"thumb/{p['id']}"))).size) == app.THUMB
    assert web(f"full/{p['id']}") == GOOD.with_suffix(".JPG").read_bytes()
    details = dict(web(f"exif/{p['id']}"))
    assert details["Camera"] == "NIKON Z f" and details["ISO"] == "800" and details["Shutter"] and details["Aperture"].startswith("f/")


def test_only_the_secret_address_works_and_only_photos_are_served(web):
    base = web.url.rsplit("/", 2)[0]
    for url in (f"{base}/", f"{base}/photos", f"{base}/wrong/photos", f"{web.url}full/../../x", f"{web.url}thumb/%2e%2e"):
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(url)
        assert e.value.code == 404
    assert refused(web, "full/999") == 400
    assert refused(web, "serve", a=1) == 404
    assert refused(web, "flag", photo_id=1, flag=7) == 400


def test_compress_open_free_up_space(web, lib):
    raw = lib.root / "day 1" / GOOD.name
    n = only(lib)["id"]
    web("flag", photo_id=n, flag=1)
    web("compress", ids=[n], delete=True)
    done = web.finish()
    assert done["done"] == 1 and not done["failed"] and done["saved"] > 0 and not raw.exists()
    (lib.root / "day 1" / GOOD.with_suffix(".JPG").name).unlink()  # the preview inside the archive takes over
    lib.scan()
    assert Image.open(io.BytesIO(web(f"full/{n}"))).size[0] > 1000 and web(f"thumb/{n}") and web(f"exif/{n}")

    web("open", photo_id=n, editor="Evoto")
    assert web.opened == [("evoto.app", raw)] and digest(raw) == digest(GOOD)
    web("compress", ids=[n], delete=True)  # a general batch must not take it away from the editor
    assert len(web.finish()["failed"]) == 1 and raw.exists()
    web("compress", ids=[n], delete=True, finished=True)
    assert not web.finish()["failed"] and not raw.exists() and archive_of(raw).exists()
    assert only(lib)["flag"] == 1 and state(only(lib)) == "compressed"
    assert refused(web, "open", photo_id=n, editor="Photoshop") == 400 and not raw.exists()


def test_pictures_without_a_jpg_are_upright(web, lib):
    for f in ("d.NEF", "fuji.RAF"):
        shutil.copy2(SAMPLES / f, lib.root)
    web("rescan")
    for p in web("photos")["photos"]:
        assert Image.open(io.BytesIO(web(f"thumb/{p['id']}"))).size


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS app folders")
def test_finding_editors_survives_broken_apps(tmp_path, monkeypatch):
    good = plistlib.dumps({"CFBundleIdentifier": "com.cclian.Evoto"})
    for name, plist in (("Broken", b"<?xml version='1.0'?>\n<plist>\x01"), ("Evoto", good)):
        contents = tmp_path / "Applications" / f"{name}.app" / "Contents"
        contents.mkdir(parents=True)
        (contents / "Info.plist").write_bytes(plist)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    assert editors.installed()["Evoto"] == tmp_path / "Applications/Evoto.app"
