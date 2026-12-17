"""Edit lists ("EDL"): every video is an ordered list of clips taken from raw footage, plus
video-wide settings. All editing (split, reorder, trim, looks, speed, transitions, text...)
changes only this list; `render_edl` turns it into a video. Nothing is ever destructive.

EDL (JSON):
{
  "layout": "vertical" | "horizontal" | "original",
  "loop": bool,                         # auto shorts: the push-in "breathes" so replays join up
  "look": "moody", "strength": 1.0, "adjust": {},          # video default colour
  "clips": [{
      "id": "c1", "source_id": 5, "in": 12.3, "out": 20.0, "title": "",
      "look": null, "strength": null, "adjust": null,       # null = use the video default
      "speed": 1.0, "volume": 1.0, "fade_in": 0.0, "fade_out": 0.0, "boost": false,
      "framing": {"mode": "blur" | "crop", "x": 0.5, "zoom": 1.0, "push_in": true},
      "transition": {"type": "cut" | "dissolve" | "dip", "dur": 0.25}   # into this clip
  }],
  "hook": {"text": "", "show": true, "position": "top", "size": 1.0, "duration": 2.8},
  "texts": [{"text": "", "start": 0, "end": 3, "position": "bottom", "size": 0.7}],
  "music": {"enabled": false, "track": null, "volume_db": -16, "duck": true},
  "fades": {"in": 0.0, "out": 0.0}       # video fade from/to black (long videos)
}
"""
from __future__ import annotations

import copy
import math
import random
import uuid
from pathlib import Path
from typing import Callable

from .. import ffmpeg as ff
from .grade import ClipNormalization, Grade, filter_chain
from .reframe import _esc_path, fit_hook

POSITIONS = {"top": 0.20, "middle": 0.45, "bottom": 0.74}


# ---------------------------------------------------------------- model helpers
def new_id() -> str:
    return "c" + uuid.uuid4().hex[:7]


def make_clip(source_id: int, t_in: float, t_out: float, **kw) -> dict:
    clip = {"id": new_id(), "source_id": int(source_id), "in": round(float(t_in), 3), "out": round(float(t_out), 3),
            "title": "", "look": None, "strength": None, "adjust": None, "speed": 1.0, "volume": 1.0,
            "fade_in": 0.0, "fade_out": 0.0, "boost": False,
            "framing": {"mode": "blur", "x": 0.5, "zoom": 1.0, "push_in": True},
            "transition": {"type": "cut", "dur": 0.25}}
    for k, v in kw.items():
        if isinstance(v, dict) and isinstance(clip.get(k), dict):
            clip[k] = {**clip[k], **v}
        else:
            clip[k] = v
    return clip


def make_edl(layout: str, clips: list[dict], **kw) -> dict:
    edl = {"layout": layout, "loop": False, "look": None, "strength": 1.0, "adjust": {},
           "clips": clips, "hook": {"text": "", "show": True, "position": "top", "size": 1.0, "duration": 2.8},
           "texts": [], "music": {"enabled": False, "track": None, "volume_db": -16, "duck": True},
           "fades": {"in": 0.0, "out": 0.0}}
    for k, v in kw.items():
        edl[k] = {**edl[k], **v} if isinstance(v, dict) and isinstance(edl.get(k), dict) else v
    return edl


def clip_len(c: dict) -> float:
    """Length of a clip on the output timeline (after speed)."""
    return max(float(c["out"]) - float(c["in"]), 0.0) / max(float(c.get("speed") or 1.0), 0.1)


def _overlap(c: dict, prev: dict | None) -> float:
    if prev is None:
        return 0.0
    t = c.get("transition") or {}
    if t.get("type", "cut") == "cut":
        return 0.0
    return max(0.0, min(float(t.get("dur", 0.25)), clip_len(c) / 3, clip_len(prev) / 3))


def offsets(edl: dict) -> list[float]:
    """Start time of each clip on the output timeline (dissolves overlap)."""
    out, t, prev = [], 0.0, None
    for c in edl["clips"]:
        t -= _overlap(c, prev)
        out.append(t)
        t += clip_len(c)
        prev = c
    return out


def total_duration(edl: dict) -> float:
    if not edl["clips"]:
        return 0.0
    return offsets(edl)[-1] + clip_len(edl["clips"][-1])


def locate(edl: dict, t: float) -> tuple[int, float]:
    """Output time -> (clip index, source time inside that clip)."""
    offs = offsets(edl)
    for i in range(len(edl["clips"]) - 1, -1, -1):
        if t >= offs[i] - 1e-6:
            c = edl["clips"][i]
            return i, float(c["in"]) + (t - offs[i]) * float(c.get("speed") or 1.0)
    return 0, float(edl["clips"][0]["in"])


# ---------------------------------------------------------------- editing operations
def split_at(edl: dict, t: float) -> dict:
    edl = copy.deepcopy(edl)
    i, src_t = locate(edl, t)
    c = edl["clips"][i]
    if src_t - c["in"] < 0.2 or c["out"] - src_t < 0.2:
        return edl
    a, b = copy.deepcopy(c), copy.deepcopy(c)
    a["out"] = round(src_t, 3)
    b["in"] = round(src_t, 3)
    b["id"] = new_id()
    b["transition"] = {"type": "cut", "dur": 0.25}
    a["fade_out"] = 0.0
    b["fade_in"] = 0.0
    edl["clips"][i:i + 1] = [a, b]
    return edl


def delete_clip(edl: dict, clip_id: str) -> dict:
    edl = copy.deepcopy(edl)
    if len(edl["clips"]) > 1:
        edl["clips"] = [c for c in edl["clips"] if c["id"] != clip_id]
    return edl


def move_clip(edl: dict, clip_id: str, new_index: int) -> dict:
    edl = copy.deepcopy(edl)
    idx = next(i for i, c in enumerate(edl["clips"]) if c["id"] == clip_id)
    c = edl["clips"].pop(idx)
    edl["clips"].insert(max(0, min(new_index, len(edl["clips"]))), c)
    return edl


def duplicate_clip(edl: dict, clip_id: str) -> dict:
    edl = copy.deepcopy(edl)
    idx = next(i for i, c in enumerate(edl["clips"]) if c["id"] == clip_id)
    d = copy.deepcopy(edl["clips"][idx])
    d["id"] = new_id()
    edl["clips"].insert(idx + 1, d)
    return edl


def trim_clip(edl: dict, clip_id: str, t_in: float | None = None, t_out: float | None = None,
              source_duration: float | None = None) -> dict:
    edl = copy.deepcopy(edl)
    c = next(c for c in edl["clips"] if c["id"] == clip_id)
    if t_in is not None:
        c["in"] = round(max(0.0, min(float(t_in), c["out"] - 0.5)), 3)
    if t_out is not None:
        hi = source_duration if source_duration else 1e9
        c["out"] = round(min(hi, max(float(t_out), c["in"] + 0.5)), 3)
    return edl


def insert_clip(edl: dict, clip: dict, index: int | None = None) -> dict:
    edl = copy.deepcopy(edl)
    edl["clips"].insert(len(edl["clips"]) if index is None else index, clip)
    return edl


def update_clip(edl: dict, clip_id: str, **fields) -> dict:
    edl = copy.deepcopy(edl)
    c = next(c for c in edl["clips"] if c["id"] == clip_id)
    for k, v in fields.items():
        c[k] = {**c[k], **v} if isinstance(v, dict) and isinstance(c.get(k), dict) else v
    return edl


def remove_range(edl: dict, a: float, b: float) -> dict:
    """Cut an output-time range out of the timeline (used to migrate old 'cuts')."""
    edl = split_at(split_at(edl, b), a)
    offs = offsets(edl)
    keep = []
    for c, o in zip(edl["clips"], offs):
        mid = o + clip_len(c) / 2
        if not (a - 1e-3 <= mid <= b + 1e-3):
            keep.append(c)
    if keep:
        edl["clips"] = keep
    return edl


# ---------------------------------------------------------------- rendering
def _push_expr(push: float, offset: float, clip_out_len: float, total: float, speed: float, loop: bool) -> str:
    """Zoom factor expression over the clip's own `t` (source seconds). Uses the position on
    the whole timeline so zoom continues across cuts. Loops 'breathe' (in then out) so the
    last frame matches the first."""
    if push <= 0:
        return "1"
    T = max(total, 0.1)
    g = f"({offset:.4f}+t/{speed:.4f})"
    if loop:
        return f"(1+{push}*sin(PI*{g}/{T:.4f}))"
    return f"(1+{push}*{g}/{T:.4f})"


def _clip_video(i: int, c: dict, layout: str, size: tuple[int, int], grade: Grade, norm: ClipNormalization | None,
                fps: float, settings, push: float, offset: float, total: float, loop: bool) -> str:
    """Graph for clip i: input [i:v] -> [v{i}] at the output size, graded, laid out, at speed."""
    out_w, out_h = size
    chain = filter_chain(grade, norm, width=out_w)
    spd = float(c.get("speed") or 1.0)
    fr = c.get("framing") or {}
    p = push if fr.get("push_in", True) else 0.0
    z = _push_expr(p, offset, clip_len(c), total, spd, loop)
    tail = f"setpts=(PTS-STARTPTS)/{spd:.4f},fps={fps:.4f},settb=AVTB,setsar=1,format=yuv420p10le"
    if layout == "vertical" and fr.get("mode", "blur") == "crop":
        zoom = max(1.0, float(fr.get("zoom", 1.0)))
        x = min(max(float(fr.get("x", 0.5)), 0.0), 1.0)
        return (f"[{i}:v]scale=w=-2:h='trunc({out_h}*{zoom:.3f}*{z}/2)*2':eval=frame:flags=lanczos,{chain},"
                f"crop={out_w}:{out_h}:'(iw-{out_w})*{x:.3f}':'(ih-{out_h})/2',{tail}[v{i}]")
    if layout == "vertical":
        fg_h = int(out_w * 9 / 16 // 2 * 2) - 2
        work_w = int(round(out_w * (1 + p) / 2) * 2)
        bw, bh = out_w // 4, out_h // 4
        dim = settings.background_dim
        return (f"[{i}:v]scale={work_w}:-2:flags=lanczos,{chain},split=2[f{i}][b{i}];"
                f"[b{i}]scale={bw}:{bh}:force_original_aspect_ratio=increase,crop={bw}:{bh},"
                f"gblur=sigma={settings.blur_sigma / 4:.2f},colorchannelmixer=rr={dim}:gg={dim}:bb={dim},"
                f"scale={out_w}:{out_h}:flags=bicubic,setsar=1[bg{i}];"
                f"[f{i}]scale=w='trunc({out_w}*{z}/2)*2':h=-2:eval=frame:flags=lanczos,crop={out_w}:{fg_h},setsar=1[fg{i}];"
                f"[bg{i}][fg{i}]overlay=x=0:y=(H-h)/2:shortest=1,{tail}[v{i}]")
    if layout == "horizontal":
        return (f"[{i}:v]scale=w='trunc({out_w}*{z}/2)*2':h='trunc({out_h}*{z}/2)*2':eval=frame:"
                f"force_original_aspect_ratio=increase:flags=lanczos,crop={out_w}:{out_h},{chain},{tail}[v{i}]")
    # original: grade only, everything scaled to the first clip's frame size
    return (f"[{i}:v]scale={out_w}:{out_h}:force_original_aspect_ratio=decrease:flags=lanczos,"
            f"pad={out_w}:{out_h}:(ow-iw)/2:(oh-ih)/2,{chain},{tail}[v{i}]")


def _atempo(speed: float) -> str:
    parts, s = [], speed
    while s > 2.0:
        parts.append("atempo=2.0")
        s /= 2.0
    while s < 0.5:
        parts.append("atempo=0.5")
        s /= 0.5
    parts.append(f"atempo={s:.4f}")
    return ",".join(parts)


def _clip_audio(i: int, c: dict, has_audio: bool) -> str:
    L = clip_len(c)
    spd = float(c.get("speed") or 1.0)
    if not has_audio:
        return f"anullsrc=r=48000:cl=stereo,atrim=duration={L:.3f}[a{i}]"
    f = [f"[{i}:a]aresample=48000,aformat=channel_layouts=stereo,asetpts=PTS-STARTPTS"]
    if abs(spd - 1.0) > 1e-3:
        f.append(_atempo(spd))
    vol = float(c.get("volume", 1.0))
    if abs(vol - 1.0) > 1e-3:
        f.append(f"volume={vol:.3f}")
    if c.get("boost"):
        f.append("equalizer=f=110:t=o:w=1.2:g=3,equalizer=f=2500:t=o:w=1:g=1.5")   # fuller exhaust, crisper pops
    fi, fo = float(c.get("fade_in") or 0), float(c.get("fade_out") or 0)
    fi, fo = max(fi, 0.02), max(fo, 0.02)            # tiny fades so joins never click
    f.append(f"afade=t=in:d={fi:.3f},afade=t=out:st={max(L - fo, 0):.3f}:d={fo:.3f}")
    f.append(f"atrim=duration={L:.3f}")
    return ",".join(f) + f"[a{i}]"


def _text_filter(textfile: Path, font: str | Path, frame_w: int, frame_h: int, start: float, end: float,
                 position: str, size_frac: float, base: float) -> str:
    """Centered text lines that fade in/out between start and end and never leave the frame."""
    text = " ".join(textfile.read_text(encoding="utf-8").split())
    lines, size = fit_hook(text, font, frame_w, int(frame_w * base * size_frac))
    y_top = int(frame_h * POSITIONS.get(position, 0.2))
    if len(lines) > 1 and position == "top":
        y_top = max(int(y_top - (len(lines) - 1) * size * 1.25 * 0.6), int(size * 0.8))
    if position == "bottom":
        y_top = min(y_top, int(frame_h - size * 1.3 * len(lines) - frame_h * 0.06))
    fin, fout = 0.35, 0.5
    dur = max(end - start, 0.2)
    alpha = (f"if(lt(t-{start:.3f},{fin}),(t-{start:.3f})/{fin},"
             f"if(lt(t-{start:.3f},{dur - fout:.3f}),1,max(0,({end:.3f}-t)/{fout})))")
    parts = []
    for k, line in enumerate(lines):
        lf = textfile.with_name(f"{textfile.stem}_l{k}.txt")
        lf.write_text(line, encoding="utf-8")
        parts.append(f"drawtext=fontfile='{_esc_path(font)}':textfile='{_esc_path(lf)}':fontsize={size}:"
                     f"fontcolor=white:alpha='{alpha}':x=(w-text_w)/2:y={int(y_top + k * size * 1.25)}:"
                     f"shadowcolor=black@0.45:shadowx=0:shadowy={max(2, size // 18)}:"
                     f"enable='between(t,{start:.3f},{end:.3f})'")
    return ",".join(parts)


def output_size(edl: dict, settings, preview: bool, first_info=None) -> tuple[int, int]:
    if edl["layout"] == "vertical":
        w, h = settings.short_size
    elif edl["layout"] == "horizontal":
        w, h = settings.long_size
    else:
        w, h = (first_info.width, first_info.height) if first_info else settings.long_size
    if preview:
        scale = 540 / min(w, h)
        w, h = int(w * scale) // 2 * 2, int(h * scale) // 2 * 2
    return w, h


def render_edl(edl: dict, out: str | Path, settings, resolve_source: Callable[[int], Path],
               grade_for: Callable[[dict], Grade], norm_for: Callable[[Path, float, float, Grade], ClipNormalization] | None = None,
               font: str | Path | None = None, work_dir: Path | None = None, music_path: Path | None = None,
               preview: bool = False) -> tuple[Path, list[tuple[float, str]]]:
    """Render an edit list. Returns (output path, chapters [(start, title)])."""
    clips = edl["clips"]
    if not clips:
        raise ValueError("the edit list has no clips")
    out = Path(out)
    work_dir = Path(work_dir or out.parent)
    work_dir.mkdir(parents=True, exist_ok=True)
    srcs = [resolve_source(c["source_id"]) for c in clips]
    infos = {}
    for p in srcs:
        if p not in infos:
            infos[p] = ff.probe(p)
    first = infos[srcs[0]]
    size = output_size(edl, settings, preview, first)
    fps = settings.fps or first.fps or 30.0
    total = total_duration(edl)
    offs = offsets(edl)
    push = settings.push_in if edl["layout"] in ("vertical", "horizontal") else 0.0
    if edl["layout"] == "horizontal":
        push = min(push, 0.03)                       # long videos: barely-there drift

    args: list[str] = []
    graph: list[str] = []
    for i, (c, src) in enumerate(zip(clips, srcs)):
        src_len = float(c["out"]) - float(c["in"])
        args += ["-ss", f"{float(c['in']):.3f}", "-t", f"{src_len:.3f}", "-i", str(src)]
        g = grade_for(c)
        if preview:
            g = Grade(**g.__dict__)
            g.grain = 0
        norm = norm_for(src, float(c["in"]), src_len, g) if norm_for else None
        graph.append(_clip_video(i, c, edl["layout"], size, g, norm, fps, settings, push, offs[i], total,
                                 bool(edl.get("loop"))))
        graph.append(_clip_audio(i, c, infos[src].has_audio))

    # join clips one by one: cut = concat, dissolve = xfade, dip = through black
    v, a, t_end = "[v0]", "[a0]", clip_len(clips[0])
    for i in range(1, len(clips)):
        c, ov = clips[i], _overlap(clips[i], clips[i - 1])
        typ = (c.get("transition") or {}).get("type", "cut")
        if typ == "cut" or ov < 0.04:
            graph.append(f"{v}{a}[v{i}][a{i}]concat=n=2:v=1:a=1[jv{i}][ja{i}]")
            t_end += clip_len(c)
        else:
            tr = "fadeblack" if typ == "dip" else "fade"
            graph.append(f"{v}[v{i}]xfade=transition={tr}:duration={ov:.3f}:offset={t_end - ov:.3f}[jv{i}]")
            graph.append(f"{a}[a{i}]acrossfade=d={ov:.3f}:c1=qsin:c2=qsin[ja{i}]")
            t_end += clip_len(c) - ov
        v, a = f"[jv{i}]", f"[ja{i}]"

    # text: hook + extra overlays
    texts = []
    hook = edl.get("hook") or {}
    if font and hook.get("show", True) and (hook.get("text") or "").strip():
        texts.append({"text": hook["text"], "start": 0.0, "end": float(hook.get("duration", 2.8)),
                      "position": hook.get("position", "top"), "size": float(hook.get("size", 1.0)), "base": 0.058})
    for tx in edl.get("texts") or []:
        if font and (tx.get("text") or "").strip():
            texts.append({**tx, "base": 0.042})
    vf = []
    for k, tx in enumerate(texts):
        tf = work_dir / f"text_{k}.txt"
        tf.write_text(tx["text"], encoding="utf-8")
        base = tx["base"] if edl["layout"] == "vertical" else tx["base"] * 0.62
        vf.append(_text_filter(tf, font, size[0], size[1], float(tx.get("start", 0)), float(tx.get("end", 3)),
                               tx.get("position", "bottom"), float(tx.get("size", 1.0)), base))
    fades = edl.get("fades") or {}
    if float(fades.get("in") or 0) > 0:
        vf.append(f"fade=t=in:d={float(fades['in']):.3f}")
    if float(fades.get("out") or 0) > 0:
        vf.append(f"fade=t=out:st={max(t_end - float(fades['out']), 0):.3f}:d={float(fades['out']):.3f}")
    graph.append(f"{v}{','.join(vf) if vf else 'null'}[vout]")

    # audio: optional music under the exhaust, then platform loudness (dynamics kept)
    mus = edl.get("music") or {}
    if music_path and mus.get("enabled"):
        mdur = ff.duration(music_path)
        off = random.uniform(0, max(mdur - t_end - 1, 0)) if mdur > t_end + 2 else 0
        args += ["-ss", f"{off:.2f}", "-t", f"{t_end + 0.5:.2f}", "-i", str(music_path)]
        mi = len(clips)
        graph.append(f"[{mi}:a]aresample=48000,aformat=channel_layouts=stereo,volume={float(mus.get('volume_db', -16))}dB,"
                     f"afade=t=in:d=1.0,afade=t=out:st={max(t_end - 1.2, 0):.2f}:d=1.2[mu]")
        if mus.get("duck", True):                    # music dips when the engine gets loud
            graph.append(f"{a}asplit=2[ex][key];[mu][key]sidechaincompress=threshold=0.05:ratio=6:attack=20:release=400[mud];"
                         f"[ex][mud]amix=inputs=2:duration=first:normalize=0[amx]")
        else:
            graph.append(f"{a}[mu]amix=inputs=2:duration=first:normalize=0[amx]")
        a = "[amx]"
    graph.append(f"{a}loudnorm=I=-14:TP=-1.0:LRA=11[aout]")

    if preview:
        venc = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "26", "-pix_fmt", "yuv420p"]
        aenc = ["-c:a", "aac", "-b:a", "128k"]
    else:
        venc = [*ff.video_codec_args(settings.encoder, settings.bitrate_master), *ff.COLOR_TAGS]
        aenc = ff.AUDIO_ARGS
    ff.run(args + ["-filter_complex", ";".join(graph), "-map", "[vout]", "-map", "[aout]", *venc, *aenc,
                   "-movflags", "+faststart", str(out)])
    chapters, part = [], 0
    for c, o in zip(clips, offs):
        if c.get("title"):
            chapters.append((max(o, 0.0), c["title"]))
    return out, chapters
