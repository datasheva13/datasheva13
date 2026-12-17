"""Fine-tune sliders on top of any look. Every value is -1..1 (0 = untouched), except
clarity / grain / vignette which are 0..1 absolute amounts (None = keep the look's value)."""
from __future__ import annotations

from .grade import Grade

SLIDERS = {
    "exposure": ("Exposure", -1, 1), "contrast": ("Contrast", -1, 1), "highlights": ("Highlights", -1, 1),
    "shadows": ("Shadows", -1, 1), "saturation": ("Saturation", -1, 1), "warmth": ("Warmth", -1, 1),
    "tint": ("Tint", -1, 1), "clarity": ("Bike clarity", 0, 1), "grain": ("Grain", 0, 1),
    "vignette": ("Vignette", 0, 1),
}


def apply_adjustments(grade: Grade, adj: dict | None) -> Grade:
    if not adj:
        return grade
    g = Grade(**grade.__dict__)
    v = lambda k: float(adj.get(k) or 0.0)            # noqa: E731
    g.exposure_ev = getattr(grade, "exposure_ev", 0.0) + 0.8 * v("exposure")
    g.base_contrast = max(0.7, grade.base_contrast * (1 + 0.25 * v("contrast")))
    g.saturation = max(0.0, grade.saturation * (1 + 0.5 * v("saturation")))
    curve = [list(p) for p in grade.curve_master]
    for p in curve:
        x = p[0]
        if x <= 0.3:
            p[1] = min(max(p[1] + 0.06 * v("shadows") * (1 - abs(x - 0.2) * 2), 0.0), 1.0)
        if x >= 0.7:
            p[1] = min(max(p[1] + 0.05 * v("highlights") * (1 - abs(x - 0.85) * 2), 0.0), 1.0)
    g.curve_master = curve
    w, t = v("warmth"), v("tint")
    g.highlights_rgb = [grade.highlights_rgb[0] + 0.05 * w, grade.highlights_rgb[1] - 0.04 * t,
                        grade.highlights_rgb[2] - 0.05 * w]
    g.midtones_rgb = [grade.midtones_rgb[0] + 0.03 * w, grade.midtones_rgb[1] - 0.03 * t,
                      grade.midtones_rgb[2] - 0.03 * w]
    for k, field in (("clarity", "bike_clarity"), ("grain", None), ("vignette", None)):
        if adj.get(k) is not None:
            val = float(adj[k])
            if k == "grain":
                g.grain = round(val * 12, 2)
            elif k == "vignette":
                g.vignette = val * 0.7
            else:
                g.bike_clarity = val
    return g
