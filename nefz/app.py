"""The gallery window: a small web page, served to this computer only, shown in its own window."""

import io
import json
import mimetypes
import secrets
import shutil
import subprocess
import threading
from fractions import Fraction
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import ExifTags, Image, ImageOps

from nefz import _core, editors
from nefz.library import Library, LibraryError, archive_of, state

PAGE = Path(__file__).parent / "web" / "index.html"
THUMB = 480
Image.MAX_IMAGE_PIXELS = 150_000_000  # a GFX100RF JPEG has 102 million
ROTATE = {  # EXIF orientation: how to turn the stored picture upright
    2: Image.Transpose.FLIP_LEFT_RIGHT, 3: Image.Transpose.ROTATE_180, 4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE, 6: Image.Transpose.ROTATE_270, 7: Image.Transpose.TRANSVERSE, 8: Image.Transpose.ROTATE_90,
}  # fmt: skip


class Batch:
    """The compression job running in the background, if any."""

    def __init__(self, lib: Library):
        self.lib = lib
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.status = {"running": False, "total": 0, "done": 0, "saved": 0, "failed": [], "deleted": False, "number": 0}

    def start(self, ids: list[int], delete: bool) -> None:
        photos = [self.lib.photo(i) for i in ids]
        with self.lock:
            if self.status["running"]:
                raise LibraryError("Photos are already being compressed.")
            self.stop = threading.Event()
            number = self.status["number"] + 1
            self.status = {"running": True, "total": len(photos), "done": 0, "saved": 0, "failed": [], "deleted": delete, "number": number}
        threading.Thread(target=self._run, args=(photos, delete, self.stop)).start()

    def _run(self, photos: list, delete: bool, stop: threading.Event) -> None:
        try:
            for photo, error in self.lib.compress_all(photos, delete, stop=stop):
                packed = self.lib.photo(photo["id"])["packed"]
                with self.lock:
                    self.status["done"] += 1
                    if error:
                        self.status["failed"].append(f"{photo['path']}: {error}")
                    elif packed:
                        self.status["saved"] += photo["size"] - packed
        finally:
            with self.lock:
                self.status["running"] = False


class Gallery:
    """What the page can ask for. Photos are always addressed by their number in the index, never by path."""

    def __init__(self, lib: Library):
        self.lib = lib
        self.batch = Batch(lib)
        self.editors = editors.installed()
        self.thumbs = lib.home / "thumbs"
        self.thumbs.mkdir(exist_ok=True)
        self.decoding = threading.Semaphore(4)  # full-size JPEGs need a lot of memory while being read

    # --- pictures

    def _picture(self, photo) -> Path | bytes:
        """The JPEG shot with the raw, or else the preview inside the raw."""
        if photo["jpg"] and (jpg := self.lib.root / photo["jpg"]).is_file():
            return jpg
        raw = self.lib.root / photo["path"]
        source = raw if raw.exists() else archive_of(raw)
        data, turn = _core.preview(source), ROTATE.get(_core.info(source).orientation)
        if turn is None:
            return data
        out = io.BytesIO()
        with self.decoding, Image.open(io.BytesIO(data)) as im:
            im.transpose(turn).save(out, "JPEG", quality=92)
        return out.getvalue()

    def full(self, photo_id: int) -> bytes:
        p = self._picture(self.lib.photo(photo_id))
        return p.read_bytes() if isinstance(p, Path) else p

    def thumb(self, photo_id: int) -> bytes:
        photo = self.lib.photo(photo_id)
        jpg = self.lib.root / photo["jpg"] if photo["jpg"] else None
        version = jpg.stat().st_mtime_ns if jpg and jpg.is_file() else "preview"
        cached = self.thumbs / f"{photo_id}-{version}.jpg"
        if not cached.exists():
            p = self._picture(photo)
            with self.decoding, Image.open(p if isinstance(p, Path) else io.BytesIO(p)) as im:
                im.draft("RGB", (THUMB, THUMB))  # decodes at reduced size, many times faster
                im = ImageOps.exif_transpose(im)
                im.thumbnail((THUMB, THUMB))
                tmp = cached.with_suffix(f".{secrets.token_hex(4)}")
                im.convert("RGB").save(tmp, "JPEG", quality=82)
                tmp.replace(cached)
        return cached.read_bytes()

    # --- data

    def photos(self) -> dict:
        rows = [
            {k: p[k] for k in ("id", "taken", "model", "iso", "size", "packed", "note", "flag")}
            | {"name": Path(p["path"]).name, "folder": Path(p["path"]).parent.as_posix(), "state": state(p)}
            for p in self.lib.photos()
            if state(p) != "missing"
        ]
        return {"folder": self.lib.root.name, "photos": rows, "editors": {n: n in self.editors for n in editors.EDITORS}}

    def exif(self, photo_id: int) -> list[tuple[str, str]]:
        photo = self.lib.photo(photo_id)
        p = self._picture(photo)
        with Image.open(p if isinstance(p, Path) else io.BytesIO(p)) as im:
            size, tags = im.size, im.getexif().get_ifd(ExifTags.IFD.Exif)
        tag = {ExifTags.TAGS.get(k, k): v for k, v in tags.items()}
        out = [("Camera", photo["model"]), ("Taken", photo["taken"]), ("ISO", photo["iso"])]
        if lens := str(tag.get("LensModel", "")).strip("\0 "):
            out.append(("Lens", lens))
        if t := tag.get("ExposureTime"):
            t = Fraction(float(t)).limit_denominator(32000)
            out.append(("Shutter", f"{float(t):g} s" if t >= Fraction(1, 3) else f"1/{round(1 / t)} s"))
        if f := tag.get("FNumber"):
            out.append(("Aperture", f"f/{float(f):g}"))
        if mm := tag.get("FocalLength"):
            full_frame = tag.get("FocalLengthIn35mmFilm")
            same = not full_frame or round(float(mm)) == full_frame
            out.append(("Focal length", f"{float(mm):g} mm" + ("" if same else f" ({full_frame} mm equivalent)")))
        if ev := tag.get("ExposureBiasValue"):
            out.append(("Exposure comp.", f"{float(ev):+.1f} EV"))
        out.append(("Picture shown", f"{size[0]} × {size[1]}" + ("" if isinstance(p, Path) else ", from inside the raw")))
        return [(k, str(v)) for k, v in out if v not in (None, "")]

    # --- actions

    def flag(self, photo_id: int, flag: int) -> dict:
        if flag not in (-1, 0, 1):
            raise LibraryError("Unknown flag.")
        self.lib.update(photo_id, flag=flag)
        return {}

    def open(self, photo_id: int, editor: str) -> dict:
        if editor not in self.editors:
            raise LibraryError(f"{editor} isn't installed.")
        photo = self.lib.photo(photo_id)
        self.lib.in_use.add(photo_id)  # first, so a running batch can't take the raw away again
        try:
            editors.open_with(self.editors[editor], self.lib.restore(photo))
        except subprocess.SubprocessError as e:
            raise LibraryError(f"{editor} couldn't open the photo: {getattr(e, 'stderr', None) or e}") from e
        return {}

    def restore(self, photo_id: int) -> dict:
        self.lib.restore(self.lib.photo(photo_id))
        return {}

    def compress(self, ids: list[int], delete: bool, finished: bool = False) -> dict:
        """`finished`: the user says they're done with these in their editor."""
        if finished:
            self.lib.in_use.difference_update(ids)
        self.batch.start(ids, delete)
        return {}

    def stop(self) -> dict:
        self.batch.stop.set()
        return {}

    def rescan(self) -> dict:
        self.lib.scan()
        return {}


def serve(lib: Library) -> tuple[ThreadingHTTPServer, str, Gallery]:
    """Start the gallery's server. Only someone who knows the random address can use it."""
    gallery = Gallery(lib)
    token = secrets.token_urlsafe(24)
    actions = {a.__name__: a for a in (gallery.flag, gallery.open, gallery.restore, gallery.compress, gallery.stop, gallery.rescan)}

    class Handler(BaseHTTPRequestHandler):
        def _send(self, body: bytes, kind: str, status: int = 200, cache: bool = False) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "max-age=86400" if cache else "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, data: object, status: int = 200) -> None:
            self._send(json.dumps(data).encode(), "application/json", status)

        def _answer(self, reply) -> None:
            try:
                reply()
            except (BrokenPipeError, ConnectionResetError):
                pass  # the page moved on before the picture arrived
            except (LibraryError, ValueError, OSError, KeyError, TypeError, Image.DecompressionBombError) as e:
                self._json({"error": str(e)}, 400)

        def _path(self) -> list[str] | None:
            parts = self.path.split("?")[0].strip("/").split("/")
            if secrets.compare_digest(parts[0], token):
                return parts[1:]
            self._send(b"", "text/plain", 404)
            return None

        def do_GET(self) -> None:
            match self._path():
                case None:
                    return
                case []:
                    self._answer(lambda: self._send(PAGE.read_bytes(), mimetypes.types_map[".html"] + "; charset=utf-8"))
                case ["photos"]:
                    self._answer(lambda: self._json(gallery.photos()))
                case ["batch"]:
                    self._answer(lambda: self._json(gallery.batch.status))
                case ["exif", n] if n.isdecimal():
                    self._answer(lambda: self._json(gallery.exif(int(n))))
                case ["thumb", n] if n.isdecimal():
                    self._answer(lambda: self._send(gallery.thumb(int(n)), "image/jpeg", cache=True))
                case ["full", n] if n.isdecimal():
                    self._answer(lambda: self._send(gallery.full(int(n)), "image/jpeg", cache=True))
                case _:
                    self._send(b"", "text/plain", 404)

        def do_POST(self) -> None:
            path = self._path()
            if path is None:
                return
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            if len(path) != 1 or path[0] not in actions:
                return self._send(b"", "text/plain", 404)
            self._answer(lambda: self._json(actions[path[0]](**json.loads(body or b"{}"))))

        def log_message(self, *_: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_port}/{token}/", gallery


def run(lib: Library) -> None:
    """Show the gallery until its window is closed. A running batch then finishes the photos it's working on."""
    import webview

    lib.scan()
    if shutil.disk_usage(lib.root).free < 2 << 30:
        print("Less than 2 GB free: compressing and restoring may fail.")
    server, url, gallery = serve(lib)
    webview.create_window(f"{lib.root.name} - nefz", url, width=1440, height=920, min_size=(900, 600), background_color="#1b1b1b")
    webview.start()
    gallery.batch.stop.set()
    server.shutdown()
