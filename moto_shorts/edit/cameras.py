"""Camera colour profiles: turn each camera's flat/log recording into a neutral starting point,
so the looks (Moody, Golden...) look the same whatever camera shot the footage.

- gopro_flat: GoPro "Flat" (the base contrast/saturation already in every look).
- dji_dlogm:  DJI D-Log M. Uses DJI's official LUT if you put it at presets/cameras/dji_dlogm.cube
              (download "OSMO Action 6 D-LogM to Rec.709" from dji.com/lut); otherwise a built-in
              approximation (more contrast and colour than GoPro Flat).
- standard:   already-normal footage (phones, edited uploads, DJI "Normal" colour): gentler base.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from .. import ffmpeg as ff
from .grade import Grade

PROFILES = {"gopro_flat": "GoPro Flat", "dji_dlogm": "DJI D-Log M", "standard": "Standard colour"}


def detect_camera(path: str | Path) -> str:
    """'gopro' | 'dji' | 'other' from the file's metadata and name."""
    p = Path(path)
    out = subprocess.run([ff.FFPROBE, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(p)],
                         capture_output=True, text=True)
    blob = (out.stdout or "").lower()
    if p.name.upper().startswith("DJI_") or '"dji' in blob or "dji " in blob or "osmo" in blob:
        return "dji"
    if "gopro" in blob or p.name.upper()[:2] in ("GX", "GH", "GO", "GP"):
        return "gopro"
    return "other"


def profile_for(camera: str, cfg) -> str:
    cams = cfg.get("cameras", {}) or {}
    if camera == "dji":
        return cams.get("dji_profile", "dji_dlogm")
    if camera == "gopro":
        return cams.get("gopro_profile", "gopro_flat")
    return cams.get("other_profile", "standard")


def apply_profile(grade: Grade, profile: str, cfg) -> Grade:
    if profile in (None, "", "gopro_flat"):
        return grade
    g = Grade(**grade.__dict__)
    if profile == "dji_dlogm":
        lut = cfg.path("style", "looks_dir").parent / "cameras" / "dji_dlogm.cube"
        if lut.exists():
            g.pre_lut = str(lut)                               # DJI's own conversion, then the look
        else:                                                   # approximation of D-Log M -> Rec.709
            g.base_contrast = grade.base_contrast * 1.14
            g.base_saturation = grade.base_saturation * 1.18
            g.curve_master = [[x, min(1.0, y + (0.02 if 0.6 < x < 0.95 else 0.0))] for x, y in grade.curve_master]
    elif profile == "standard":
        g.base_contrast = 1.0 + (grade.base_contrast - 1.0) * 0.35
        g.base_saturation = 1.0 + (grade.base_saturation - 1.0) * 0.35
        g.normalize_white_balance = False
    return g
