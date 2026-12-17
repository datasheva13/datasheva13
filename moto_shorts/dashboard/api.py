"""JSON API for the timeline editor."""
from __future__ import annotations

import json
import re
import threading
from pathlib import Path

import numpy as np
from fastapi import APIRouter, BackgroundTasks, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .. import ffmpeg as ff
from ..edit import timeline as tl
from ..edit.adjust import SLIDERS, apply_adjustments
from ..edit.grade import filter_chain
from ..edit.looks import all_looks, load_look

router = APIRouter(prefix="/api")
_ctx: dict = {}                     # set by app.py: pipe, run, jobs
_preview_lock = threading.Lock()
_previews: dict[int, dict] = {}     # clip_id -> {"state": "rendering"|"ready"|"error", "version": n, "error": ""}


def init(pipe, run, jobs):
    _ctx.update(pipe=pipe, run=run, jobs=jobs)


def _pipe():
    return _ctx["pipe"]


class Op(BaseModel):
    op: str
    clip: str | None = None          # clip uid inside the edit list
    t: float | None = None
    index: int | None = None
    t_in: float | None = None
    t_out: float | None = None
    source_id: int | None = None
    fields: dict | None = None


def _state(clip_id: int) -> dict:
    p = _pipe()
    row = p.db.clip(clip_id)
    if not row:
        raise HTTPException(404)
    edl = p.get_edl(clip_id)
    sources = {}
    for c in edl["clips"]:
        s = p.db.source(c["source_id"])
        if s and c["source_id"] not in sources:
            sources[c["source_id"]] = {"name": s["filename"], "duration": s["duration"]}
    return {"edl": edl, "total": tl.total_duration(edl), "offsets": tl.offsets(edl), "sources": sources,
            "can_undo": bool(json.loads(row["edl_history"] or "[]")), "can_redo": bool(json.loads(row["edl_redo"] or "[]")),
            "looks": all_looks(p.cfg), "sliders": SLIDERS, "kind": row["kind"], "hook_options":
            (json.loads(row["captions"]).get("hooks", []) if row["captions"] else []),
            "music_tracks": [t.name for t in p.music_tracks()], "preview": _previews.get(clip_id, {}),
            "job": _ctx["jobs"].get(clip_id)}


@router.get("/edl/{clip_id}")
def get_state(clip_id: int):
    return _state(clip_id)


@router.post("/edl/{clip_id}/op")
def do_op(clip_id: int, body: Op):
    p = _pipe()
    edl = p.get_edl(clip_id)
    o = body.op
    if o == "undo":
        p.undo(clip_id)
        return _state(clip_id)
    if o == "redo":
        p.redo(clip_id)
        return _state(clip_id)
    if o == "revert":
        p.revert_to_original(clip_id)
        return _state(clip_id)
    try:
        if o == "split":
            new = tl.split_at(edl, float(body.t))
        elif o == "delete":
            new = tl.delete_clip(edl, body.clip)
        elif o == "move":
            new = tl.move_clip(edl, body.clip, int(body.index))
        elif o == "duplicate":
            new = tl.duplicate_clip(edl, body.clip)
        elif o == "trim":
            c = next(c for c in edl["clips"] if c["id"] == body.clip)
            dur = p.db.source(c["source_id"])["duration"]
            new = tl.trim_clip(edl, body.clip, body.t_in, body.t_out, dur)
        elif o == "update":
            new = tl.update_clip(edl, body.clip, **(body.fields or {}))
        elif o == "update_all":                       # e.g. copy a look to every clip
            new = edl
            for c in edl["clips"]:
                new = tl.update_clip(new, c["id"], **(body.fields or {}))
        elif o == "insert":
            s = p.db.source(int(body.source_id))
            t_out = min(float(body.t_out), float(s["duration"] or body.t_out))
            clip = tl.make_clip(int(body.source_id), float(body.t_in), t_out,
                                framing={"push_in": edl["layout"] != "original"})
            idx = body.index if body.index is not None else len(edl["clips"])
            new = tl.insert_clip(edl, clip, idx)
        elif o == "video":                            # video-wide settings
            new = json.loads(json.dumps(edl))
            for k, v in (body.fields or {}).items():
                if k in ("look", "strength", "adjust", "hook", "texts", "music", "fades", "layout"):
                    new[k] = {**new[k], **v} if isinstance(v, dict) and isinstance(new.get(k), dict) and k != "adjust" else v
            if "look" in (body.fields or {}) or "strength" in (body.fields or {}):
                p.db.update_clip(clip_id, look=new.get("look"), grade_strength=new.get("strength"))
            if "hook" in (body.fields or {}) and "text" in body.fields["hook"]:
                p.db.update_clip(clip_id, hook=body.fields["hook"]["text"])
        else:
            raise HTTPException(400, f"unknown op {o}")
    except StopIteration:
        raise HTTPException(404, "clip not found")
    p.save_edl(clip_id, new)
    extra = {}
    if o == "trim":                                   # remember how much was trimmed, and where
        idx = next((k for k, c in enumerate(edl["clips"]) if c["id"] == body.clip), None)
        old = edl["clips"][idx] if idx is not None else {}
        extra = {"index": idx, "n_clips": len(edl["clips"]), "old_in": old.get("in"), "old_out": old.get("out")}
    p.log_decision("edit", clip_id, op=o, clip=body.clip, fields=body.fields, t=body.t, t_in=body.t_in,
                   t_out=body.t_out, **extra)
    return _state(clip_id)


def _render_preview(clip_id: int) -> None:
    st = _previews.setdefault(clip_id, {"version": 0})
    st.update(state="rendering", error="")
    try:
        with _preview_lock:
            _pipe().render_clip(clip_id, preview=True)
        st.update(state="ready", version=st.get("version", 0) + 1)
    except Exception as e:
        st.update(state="error", error=str(e)[-600:])


@router.post("/edl/{clip_id}/preview")
def start_preview(clip_id: int, bg: BackgroundTasks):
    _previews.setdefault(clip_id, {"version": 0})["state"] = "rendering"
    bg.add_task(_render_preview, clip_id)
    return {"ok": True}


@router.get("/edl/{clip_id}/preview.mp4")
def preview_file(clip_id: int):
    row = _pipe().db.clip(clip_id)
    p = _pipe().cfg.sub("output") / f"{row['kind']}_{clip_id}" / "timeline_preview.mp4"
    if not p.exists():
        raise HTTPException(404)
    return FileResponse(p, headers={"Cache-Control": "no-store"})


@router.post("/edl/{clip_id}/render")
def final_render(clip_id: int, bg: BackgroundTasks):
    _ctx["jobs"][clip_id] = "final render (queued)"
    bg.add_task(_ctx["run"], clip_id, "final render", _pipe().render_short_clip, clip_id)
    return {"ok": True}


@router.get("/library")
def library():
    """Your footage: rides (with their best moments) and uploads."""
    p = _pipe()
    out = []
    for s in p.db.sources("analyzed"):
        if s["usable"] == 0:
            continue
        best = []
        if s["analysis_path"] and Path(s["analysis_path"]).exists():
            an, _ = p.load_analysis(s["id"])
            tot = np.convolve(an.total, np.ones(5) / 5, mode="same")
            for i in np.argsort(tot)[::-1]:
                if all(abs(i - b) > 15 for b in best):
                    best.append(int(i))
                if len(best) >= 6:
                    break
        out.append({"id": s["id"], "name": s["filename"], "captured": s["captured_at"], "duration": s["duration"],
                    "origin": s["origin"], "best": sorted(best)})
    return sorted(out, key=lambda r: r["captured"] or "", reverse=True)


@router.get("/source/{source_id}/frame.jpg")
def source_frame(source_id: int, t: float = 0.0, w: int = 320):
    p = _pipe()
    src = p.ensure_local(source_id)
    d = p.cfg.sub("frames_cache")
    out = d / f"s{source_id}_{t:.1f}_{w}.jpg"
    if not out.exists():
        ff.extract_frame(src, max(t, 0), out, vf=f"scale={w}:-2")
    return FileResponse(out)


@router.get("/edl/{clip_id}/look.jpg")
def look_frame(clip_id: int, clip: str | None = None, look: str | None = None, strength: float | None = None,
               adjust: str | None = None, t: float | None = None, w: int = 640):
    """Graded still for the colour panel: a clip (or the video default) with any look/sliders."""
    p = _pipe()
    edl = p.get_edl(clip_id)
    c = next((c for c in edl["clips"] if c["id"] == clip), edl["clips"][0])
    tt = t if t is not None else (c["in"] + c["out"]) / 2
    trial = json.loads(json.dumps(c))
    if look is not None:
        trial["look"] = look
    if strength is not None:
        trial["strength"] = strength
    if adjust is not None:
        trial["adjust"] = json.loads(adjust)
    g = p.clip_grade(edl, trial)
    g.grain = 0
    key = abs(hash((clip_id, c["id"], round(tt, 1), w, json.dumps(trial.get("look")), trial.get("strength"),
                    json.dumps(trial.get("adjust"), sort_keys=True), json.dumps(edl.get("adjust"), sort_keys=True),
                    edl.get("look"), edl.get("strength")))) % 10**12
    out = p.cfg.sub("frames_cache") / f"look_{key}.jpg"
    if not out.exists():
        ff.extract_frame(p.ensure_local(c["source_id"]), tt, out, vf=f"scale={w}:-2,{filter_chain(g, width=w)}")
    return FileResponse(out)


class SaveLook(BaseModel):
    name: str
    look: str | None = None
    strength: float = 1.0
    adjust: dict = {}


@router.post("/looks/custom")
def save_custom_look(body: SaveLook):
    """Bake a look + strength + sliders into your own preset (shows up next to the 5 looks)."""
    p = _pipe()
    slug = re.sub(r"[^a-z0-9]+", "_", body.name.lower()).strip("_")[:30] or "my_look"
    g = apply_adjustments(load_look(body.look or "moody", p.cfg).with_strength(body.strength), body.adjust)
    data = {k: v for k, v in g.__dict__.items()}
    # bake strength: store the already-blended values at full strength
    from ..edit.grade import Grade, _lerp
    base = Grade()
    for k in ("base_contrast", "base_saturation", "saturation"):
        data[k] = _lerp(1.0, data[k], g.strength)
    data["curve_master"] = [[x, _lerp(x, y, g.strength)] for x, y in g.curve_master]
    for k in ("shadows_rgb", "midtones_rgb", "highlights_rgb"):
        data[k] = [v * g.strength for v in data[k]]
    data["greens_desat"] = data["greens_desat"] * g.strength
    data["grain"], data["vignette"] = data["grain"] * g.strength, data["vignette"] * g.strength
    data["strength"] = 1.0
    data["name"] = f"custom_{slug}"
    del base
    Grade(**data).save(p.cfg.path("style", "looks_dir") / f"custom_{slug}.yaml")
    p.log_decision("save_look", None, name=slug, look=body.look, strength=body.strength, adjust=body.adjust)
    return {"name": f"custom_{slug}", "looks": all_looks(p.cfg)}


class Thumb(BaseModel):
    t: float
    word: str | None = None


@router.post("/edl/{clip_id}/thumbframe")
def thumb_from_frame(clip_id: int, body: Thumb):
    """Use the frame at the playhead (output time) as the thumbnail background."""
    p = _pipe()
    row = p.db.clip(clip_id)
    edl = p.get_edl(clip_id)
    i, src_t = tl.locate(edl, body.t)
    c = edl["clips"][i]
    g = p.clip_grade(edl, c)
    g.grain = 0
    out_dir = p.cfg.sub("output") / f"{row['kind']}_{clip_id}" / "frames_user"
    out_dir.mkdir(parents=True, exist_ok=True)
    from ..thumbnails.make import grab_graded_frames
    frame = grab_graded_frames(p.ensure_local(c["source_id"]), [src_t], out_dir, g)[0]
    named = frame.with_name(f"frame_{int(body.t * 10)}.jpg")
    frame.rename(named)
    opts = json.loads(row["thumb_options"] or "[]") + [str(named)]
    p.db.update_clip(clip_id, thumb_options=opts)
    p.rethumb(clip_id, (body.word or row["thumb_word"] or "RIDE").upper(), len(opts) - 1)
    return {"ok": True, "thumb": f"/media/{clip_id}/thumb"}
