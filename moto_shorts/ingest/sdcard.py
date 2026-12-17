"""Import new videos straight from a camera's SD card (DJI, GoPro or anything with a DCIM folder)."""
from __future__ import annotations

import os
import shutil
import string
import sys
from pathlib import Path

VIDEO_EXT = {".mp4", ".mov"}


def card_roots() -> list[Path]:
    """Mounted drives that look like camera cards (have a DCIM folder)."""
    roots: list[Path] = []
    if sys.platform.startswith("win"):
        for letter in string.ascii_uppercase[3:]:            # D: .. Z: (C: is the system drive)
            p = Path(f"{letter}:/")
            try:
                if (p / "DCIM").is_dir():
                    roots.append(p)
            except OSError:
                pass
    else:
        for base in (Path("/Volumes"), Path("/media"), Path("/run/media"), Path("/mnt")):
            if not base.exists():
                continue
            for p in list(base.glob("*")) + list(base.glob("*/*")):
                try:
                    if (p / "DCIM").is_dir():
                        roots.append(p)
                except OSError:
                    pass
    return roots


def card_videos(root: Path) -> list[Path]:
    out = []
    for dirpath, _, files in os.walk(root / "DCIM"):
        for f in files:
            if Path(f).suffix.lower() in VIDEO_EXT and not f.startswith("."):
                out.append(Path(dirpath) / f)
    return sorted(out)


def import_from_cards(inbox: Path, already: callable, log=print, roots: list[Path] | None = None) -> int:
    """Copy new videos from every inserted card into the inbox. `already(name, size)` says
    whether a file was imported before, so nothing is copied twice (cards are left untouched)."""
    inbox.mkdir(parents=True, exist_ok=True)
    n = 0
    for root in roots if roots is not None else card_roots():
        for f in card_videos(root):
            size = f.stat().st_size
            if already(f.name, size) or (inbox / f.name).exists():
                continue
            tmp = inbox / (f.name + ".part")
            log(f"SD card: copying {f.name} ({size / 1e9:.1f} GB) ...")
            shutil.copy2(f, tmp)
            tmp.rename(inbox / f.name)
            n += 1
    return n
