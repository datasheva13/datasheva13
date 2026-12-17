"""Review dashboard: http://127.0.0.1:8765

Review each short (hook, thumbnail word, trim, grade), Approve -> POSTED (kept 7 days),
Reject -> deleted and never suggested again. Upload your own edits for grading/export.
"""
from __future__ import annotations

import json
import shutil
import threading
from datetime import datetime, timezone
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from starlette.requests import Request

from .. import ffmpeg as ff
from ..captions.generate import caption_text
from ..config import ROOT, load_config
from ..edit.grade import filter_chain
from ..edit.looks import LABELS, LOOKS, all_looks
from ..pipeline import POSTED_KEEP_DAYS, Pipeline, _age_days
from . import api

cfg = load_config()
pipe = Pipeline(cfg)
app = FastAPI(title="Moto Shorts")
templates = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))
_lock = threading.Lock()
_jobs: dict[int, str] = {}


def _tz():
    try:
        from zoneinfo import ZoneInfo
        return ZoneInfo(cfg["paths"].get("timezone", "America/Denver"))
    except Exception:
        return timezone.utc


def local_time(iso: str | None) -> str:
    """'2026-11-17T13:15:00+00:00' -> 'Nov 17, 6:15 AM MST' in your time zone."""
    if not iso:
        return ""
    t = datetime.fromisoformat(iso.replace("Z", "+00:00"))
    if t.tzinfo is None:
        t = t.replace(tzinfo=timezone.utc)
    t = t.astimezone(_tz())
    return t.strftime("%b %d, %I:%M %p %Z").replace(" 0", " ")


def mmss(sec: float | None) -> str:
    sec = float(sec or 0)
    return f"{int(sec // 60)}:{int(sec % 60):02d}"


templates.env.filters["local"] = local_time
templates.env.filters["mmss"] = mmss


def _run(clip_id: int, label: str, fn, *args) -> None:
    _jobs[clip_id] = label
    try:
        with _lock:                          # one heavy job at a time (GPU/CPU)
            fn(*args)
    finally:
        _jobs.pop(clip_id, None)


api.init(pipe, _run, _jobs)
app.include_router(api.router)


def _rerender(bg: BackgroundTasks, clip_id: int, label: str) -> None:
    clip = pipe.db.clip(clip_id)
    fn = pipe.render_short_clip if clip["kind"] == "short" else pipe.render_long_clip
    _jobs[clip_id] = label + " (queued)"
    bg.add_task(_run, clip_id, label, fn, clip_id)


def _view(r) -> dict:
    d = dict(r)
    d.pop("embedding", None)
    for k in ("captions", "hashtags", "thumb_options", "segments"):
        d[k] = json.loads(d[k]) if d.get(k) else ([] if k != "captions" else {})
    d["job"] = _jobs.get(d["id"])
    d["caption_text"] = caption_text(d.get("hook") or "", d.get("description") or "", d["hashtags"])
    d["yt_description"] = ((d.get("description") or "") + "\n\n" + " ".join(d["hashtags"])).strip()
    hooks = list(d["captions"].get("hooks", []) if isinstance(d["captions"], dict) else [])
    if d.get("hook") and d["hook"] not in hooks:
        hooks.append(d["hook"])                     # your own typed hook stays selectable
    d["hook_options"] = hooks
    d["days_left"] = max(0, round(POSTED_KEEP_DAYS - _age_days(d.get("posted_at")), 1)) if d.get("posted_at") else None
    src = pipe.db.source(d["source_id"]) if d.get("source_id") else None
    d["source_name"] = src["filename"] if src else ""
    d["source_duration"] = float(src["duration"] or 0) if src else 0
    d["cuts"] = json.loads(d["cuts"]) if d.get("cuts") else []
    d["look_now"] = d.get("look") or d.get("look_auto") or "moody"
    return d


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    review = [_view(r) for r in pipe.db.clips(("rendered", "pending", "failed"))]
    posted = [_view(r) for r in pipe.db.clips(("posted",))]
    return templates.TemplateResponse(request, "index.html", {
        "review": review, "posted": posted, "status": pipe.status(), "jobs": _jobs,
        "handoff_dir": str(cfg.path("paths", "handoff_dir")), "keep_days": POSTED_KEEP_DAYS,
        "yt_mode": cfg["youtube"].get("mode", "manual"), "looks": LOOKS, "look_labels": LABELS,
        "learned": _learned(), "n_decisions": len(pipe.db.decisions()), "now": local_time(datetime.now(timezone.utc).isoformat())})


@app.get("/media/{clip_id}/{what}")
def media(clip_id: int, what: str):
    clip = pipe.db.clip(clip_id)
    if not clip:
        raise HTTPException(404)
    if what == "preview":
        p = clip["preview_path"] or clip["social_path"] or clip["master_path"]
    elif what == "base_preview":
        p = clip["base_preview_path"] or clip["preview_path"]
    elif what == "instagram":
        p = clip["instagram_path"]
    elif what == "thumb":
        p = clip["thumb_path"]
    elif what.startswith("frame"):
        opts = json.loads(clip["thumb_options"] or "[]")
        idx = int(what[5:] or 0)
        p = opts[idx] if idx < len(opts) else None
    else:
        raise HTTPException(404)
    if not p or not Path(p).exists():
        raise HTTPException(404)
    return FileResponse(p, headers={"Cache-Control": "no-store"})


def _compare_point(clip) -> tuple[Path, float]:
    """A representative moment of the clip in its source footage."""
    if clip["kind"] == "short" and clip["source_id"]:
        return pipe.ensure_local(clip["source_id"]), clip["start"] + clip["duration"] * 0.4
    segs = [s for s in json.loads(clip["segments"] or "[]") if not s.get("teaser")] or json.loads(clip["segments"] or "[]")
    s = max(segs, key=lambda x: x["duration"])
    return pipe.ensure_local(s["source_id"]), s["start"] + s["duration"] * 0.5


@app.get("/compare/{clip_id}/{which}.jpg")
def compare(clip_id: int, which: str, strength: float | None = None, look: str | None = None, w: int = 1280):
    """Frames for the look previews and the before/after + strength sliders."""
    clip = pipe.db.clip(clip_id)
    if not clip or not (clip["base_path"] or clip["master_path"]):
        raise HTTPException(404)
    out_dir = Path(clip["base_path"] or clip["master_path"]).parent / "compare"
    out_dir.mkdir(parents=True, exist_ok=True)
    src, t = _compare_point(clip)
    tag = f"{t:.1f}_{w}"
    if which == "before":
        out = out_dir / f"before_{tag}.jpg"
        if not out.exists():
            ff.extract_frame(src, t, out, vf=f"scale={w}:-2")
    else:
        look = look if look in LOOKS else (clip["look"] or clip["look_auto"] or "moody")
        st = 1.0 if strength is None else max(0.0, min(float(strength), 1.0))
        out = out_dir / f"after_{tag}_{look}_{int(st * 100)}.jpg"
        if not out.exists():
            g = pipe.grade_for(clip, look, st)
            g.grain = 0
            ff.extract_frame(src, t, out, vf=f"scale={w}:-2,{filter_chain(g, width=w)}")
    return FileResponse(out)


@app.post("/clip/{clip_id}/look")
def set_look(clip_id: int, bg: BackgroundTasks, look: str = Form(...), strength: float = Form(1.0),
             music: str = Form("")):
    if look not in [k for k, _ in all_looks(cfg)]:
        raise HTTPException(400)
    st = max(0.0, min(strength, 1.0))
    pipe.db.update_clip(clip_id, look=look, grade_strength=st, music="1" if music else None)
    edl = pipe.get_edl(clip_id)
    edl.update(look=look, strength=st)
    edl["music"]["enabled"] = bool(music)
    pipe.save_edl(clip_id, edl)
    pipe.log_decision("look", clip_id, look=look, strength=st, scope="video")
    _rerender(bg, clip_id, f"applying the {LABELS.get(look, look)} look")
    return RedirectResponse(f"/#clip{clip_id}", status_code=303)


@app.get("/edit/{clip_id}", response_class=HTMLResponse)
def editor(request: Request, clip_id: int):
    clip = pipe.db.clip(clip_id)
    if not clip:
        raise HTTPException(404)
    pipe.get_edl(clip_id)
    return templates.TemplateResponse(request, "timeline.html", {"c": _view(clip), "clip_id": clip_id})


@app.post("/clip/{clip_id}/cuts")
def save_cuts(clip_id: int, bg: BackgroundTasks, cuts: str = Form("[]")):
    try:
        data = [[float(a), float(b)] for a, b in json.loads(cuts) if float(b) > float(a)]
    except (ValueError, TypeError):
        raise HTTPException(400, "bad cuts")
    _jobs[clip_id] = "applying your cuts (queued)"
    bg.add_task(_run, clip_id, "applying your cuts", pipe.apply_edit, clip_id, data)
    return RedirectResponse(f"/#clip{clip_id}", status_code=303)


@app.get("/long", response_class=HTMLResponse)
def long_page(request: Request):
    return templates.TemplateResponse(request, "long.html", {"days": pipe.ride_days(), "jobs": _jobs})


@app.post("/clip/{clip_id}/save")
def save(clip_id: int, title: str = Form(""), description: str = Form(""), hashtags: str = Form("")):
    tags = [t if t.startswith("#") else f"#{t}" for t in hashtags.replace(",", " ").split() if t.strip()][:3]
    pipe.db.update_clip(clip_id, title=title.strip(), description=description.strip(), hashtags=tags)
    return RedirectResponse(f"/#clip{clip_id}", status_code=303)


@app.post("/clip/{clip_id}/hook")
def set_hook(clip_id: int, bg: BackgroundTasks, hook: str = Form(""), custom: str = Form("")):
    """Pick a suggested hook or type your own -> saved and burned into the video (re-render)."""
    text = (custom or hook).strip()
    if text:
        pipe.db.update_clip(clip_id, hook=text)
        pipe.log_decision("hook", clip_id, hook=text, typed=bool(custom.strip()))
        _rerender(bg, clip_id, "putting the new hook on the video")
    return RedirectResponse(f"/#clip{clip_id}", status_code=303)


@app.post("/clip/{clip_id}/thumbnail")
def thumbnail(clip_id: int, pick: str = Form(""), word: str = Form(""), frame: int = Form(1)):
    chosen = (pick or word).strip()
    clip = pipe.db.clip(clip_id)
    chosen = chosen.split()[0].upper() if chosen else (clip["thumb_word"] or "RIDE")
    pipe.rethumb(clip_id, chosen, frame)
    pipe.log_decision("thumb_word", clip_id, word=chosen, typed=bool(word.strip() and not pick))
    return RedirectResponse(f"/#clip{clip_id}", status_code=303)


@app.post("/clip/{clip_id}/trim")
def trim(clip_id: int, bg: BackgroundTasks, start_delta: float = Form(0.0), end_delta: float = Form(0.0)):
    if start_delta or end_delta:
        pipe.trim(clip_id, start_delta, end_delta)
        _rerender(bg, clip_id, "trimming")
    return RedirectResponse(f"/#clip{clip_id}", status_code=303)


@app.post("/clip/{clip_id}/rerender")
def rerender(clip_id: int, bg: BackgroundTasks, strength: float = Form(1.0), music: str = Form("")):
    pipe.db.update_clip(clip_id, grade_strength=max(0.0, min(1.0, strength)), music="1" if music else None)
    edl = pipe.get_edl(clip_id)
    edl["strength"] = max(0.0, min(1.0, strength))
    edl["music"]["enabled"] = bool(music)
    pipe.save_edl(clip_id, edl)
    _rerender(bg, clip_id, "re-rendering")
    return RedirectResponse(f"/#clip{clip_id}", status_code=303)


@app.post("/clip/{clip_id}/new-captions")
def new_captions(clip_id: int, bg: BackgroundTasks):
    pipe.db.update_clip(clip_id, captions=None)
    _rerender(bg, clip_id, "writing new captions")
    return RedirectResponse(f"/#clip{clip_id}", status_code=303)


@app.post("/clip/{clip_id}/approve")
def approve(clip_id: int, bg: BackgroundTasks):
    def job():
        res = pipe.approve(clip_id)
        if "youtube_error" in res:
            pipe.db.update_clip(clip_id, error="YouTube upload failed: " + res["youtube_error"])
    bg.add_task(_run, clip_id, "preparing posts", job)
    return RedirectResponse("/#posted", status_code=303)


@app.post("/clip/{clip_id}/reject")
def reject(clip_id: int):
    pipe.reject(clip_id)
    return RedirectResponse("/", status_code=303)


@app.post("/upload/{kind}")
def upload(kind: str, bg: BackgroundTasks, file: UploadFile = File(...)):
    """Your own edited clip. short: blur layout + grade + 3 platform exports. long: grade only."""
    if kind not in ("short", "long", "original"):
        raise HTTPException(400)
    dest_dir = cfg.sub("uploads")
    name = Path(file.filename or "upload.mp4").name
    dest = dest_dir / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{name}"
    with open(dest, "wb") as fh:
        shutil.copyfileobj(file.file, fh, length=16 * 1024 * 1024)
    bg.add_task(_run, 0, f"processing your {kind} upload", pipe.add_upload, dest, kind)
    return RedirectResponse("/", status_code=303)


def _learned() -> list[dict]:
    try:
        return pipe.learner.insights()
    except Exception as e:                           # never break the dashboard over the panel
        return [{"habit": "rerank", "title": "Learning", "ready": False, "enabled": True, "text": f"(unavailable: {e})"}]


@app.post("/learning/toggle")
def learning_toggle(habit: str = Form(...), on: str = Form("")):
    pipe.learner.set_enabled(habit, bool(on))
    return RedirectResponse("/#learned", status_code=303)


@app.post("/learning/reset")
def learning_reset():
    pipe.learner.reset()
    return RedirectResponse("/#learned", status_code=303)


@app.post("/import-card")
def import_card(bg: BackgroundTasks):
    """Copy new videos from an inserted SD card and analyze them (no shorts are made)."""
    def job():
        pipe.ingest()
        pipe.analyze_pending()
    bg.add_task(_run, 0, "importing from SD card", job)
    return RedirectResponse("/", status_code=303)


@app.post("/run-now")
def run_now(bg: BackgroundTasks):
    bg.add_task(_run, 0, "daily run", pipe.daily)
    return RedirectResponse("/", status_code=303)


@app.post("/build-long")
def build_long(bg: BackgroundTasks, day: str = Form("")):
    bg.add_task(_run, 0, "building long video", pipe.build_long, day or None)
    return RedirectResponse("/", status_code=303)


@app.post("/gopro-token")
def gopro_token(token: str = Form(...)):
    """Save a fresh GoPro token into .env (local file, never committed)."""
    env = ROOT / ".env"
    lines = env.read_text(encoding="utf-8").splitlines() if env.exists() else []
    lines = [l for l in lines if not l.startswith("GOPRO_ACCESS_TOKEN=")] + [f"GOPRO_ACCESS_TOKEN={token.strip()}"]
    env.write_text("\n".join(lines) + "\n", encoding="utf-8")
    import os
    os.environ["GOPRO_ACCESS_TOKEN"] = token.strip()
    pipe.set_status(gopro_ok=None, gopro_error=None)
    return RedirectResponse("/", status_code=303)
