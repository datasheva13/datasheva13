"""Five color looks per video, plus an automatic pick based on the clip's own colors."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .grade import Grade

LOOKS = ["moody", "vibrant", "natural", "golden", "cold_steel"]
LABELS = {"moody": "Moody", "vibrant": "Vibrant", "natural": "Natural", "golden": "Golden", "cold_steel": "Cold steel"}


def all_looks(cfg) -> list[tuple[str, str]]:
    """Built-in looks + your saved ones: [(name, label)]."""
    out = [(k, LABELS[k]) for k in LOOKS]
    d = cfg.path("style", "looks_dir")
    for p in sorted(d.glob("custom_*.yaml")) if d.exists() else []:
        label = p.stem[len("custom_"):].replace("_", " ").title()
        out.append((p.stem, label))
    return out


def load_look(name: str, cfg) -> Grade:
    """Moody = your main preset (style.preset: the reference look); others from presets/looks/."""
    moody = Grade.load(cfg.path("style", "preset"))
    if name in (None, "", "moody"):
        return moody
    p = cfg.path("style", "looks_dir") / f"{name}.yaml"
    if not p.exists():
        return moody
    g = Grade.load(p)
    # keep the per-video correction + bike clarity settings of the main preset
    for k in ("normalize_exposure", "normalize_white_balance", "target_luma", "max_exposure_ev", "bike_clarity"):
        setattr(g, k, getattr(moody, k))
    return g


def auto_look(frames_rgb: list[np.ndarray], claude_colors: float | None = None) -> str:
    """Pick the look that suits the clip: rich color -> vibrant/golden, flat grey -> moody,
    cold/blue/snowy -> cold steel, clean middle ground -> natural.
    frames_rgb: small float frames 0..1. claude_colors: 1-5 score from the bike check (optional)."""
    if not frames_rgb:
        return "moody"
    px = np.concatenate([f.reshape(-1, 3) for f in frames_rgb])
    mx, mn = px.max(axis=1), px.min(axis=1)
    sat = float(np.mean(np.where(mx > 1e-3, (mx - mn) / np.maximum(mx, 1e-3), 0)))
    luma = px @ np.array([0.2126, 0.7152, 0.0722])
    lit = luma > 0.25                       # ignore deep shadows; warm light lives in mids + highlights
    warmth = float((px[lit, 0] - px[lit, 2]).mean()) if lit.any() else 0.0
    coolness = float((px[:, 2] - px[:, 0]).mean())
    rich = sat if claude_colors is None else 0.5 * sat + 0.5 * (claude_colors - 1) / 4 * 0.6
    if coolness > 0.06 and sat < 0.30:
        return "cold_steel"
    if rich > 0.38:
        return "golden" if warmth > 0.12 else "vibrant"
    if rich < 0.22:
        return "moody"
    return "natural" if float(luma.mean()) > 0.42 else "moody"
