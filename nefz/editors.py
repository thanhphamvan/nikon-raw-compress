"""Finding photo editors on this computer, and opening raw files with them."""

import plistlib
import subprocess
import sys
from pathlib import Path
from xml.parsers.expat import ExpatError

# name shown in the gallery: start of the app's macOS bundle identifier
EDITORS = {
    "Photoshop": "com.adobe.Photoshop",
    "Evoto": "com.cclian.Evoto",
    "Lightroom": "com.adobe.lightroomCC",
    "Lightroom Classic": "com.adobe.LightroomClassicCC",
    "Capture One": "com.captureone.",
}


def installed() -> dict[str, Path]:
    """Editors found on this computer."""
    # shortcut: macOS only, add Windows and Linux app locations here when the gallery is used there
    if sys.platform != "darwin":
        return {}
    found = {}
    for folder in (Path("/Applications"), Path.home() / "Applications"):
        for app in sorted([*folder.glob("*.app"), *folder.glob("*/*.app")]):
            try:
                with (app / "Contents/Info.plist").open("rb") as f:
                    bundle = plistlib.load(f).get("CFBundleIdentifier", "")
            except (OSError, plistlib.InvalidFileException, ValueError, ExpatError):  # some apps ship a broken one
                continue
            for name, start in EDITORS.items():
                if bundle.startswith(start):
                    found[name] = app  # the last one wins: "Photoshop 2026" after "Photoshop 2025"
    return found


def open_with(app: Path, raw: Path) -> None:
    subprocess.run(["open", "-a", app, raw], check=True, capture_output=True, text=True, timeout=30)
