"""The daily pipeline: ingest -> analyze -> bike check -> pick -> captions -> render -> queue -> cleanup."""
from __future__ import annotations

import json
import os
import random
import shutil
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from . import ffmpeg as ff
from .analyze.audio import analyze_audio
from .analyze.bikecheck import check_bike, per_second_factors
from .analyze.proxy import make_proxies
from .analyze.score import Analysis, Candidate, combine, select, windows
from .analyze.telemetry import distance_km, read_telemetry
from .analyze.video import analyze_video
from .captions.generate import CaptionSet, fallback_captions, generate_captions
from .config import Config
from .db import DB, now
from .edit.grade import Grade
from .edit.loopcut import best_loop_pair
from .edit import timeline as tl
from .edit.adjust import apply_adjustments
from .edit.cameras import apply_profile, detect_camera, profile_for
from .edit.looks import auto_look, load_look
from .edit.render import (RenderSettings, Segment, apply_cuts, normalization_for, render_instagram_rotated,
                          render_long, render_original, render_preview, render_short, render_social)
from .ingest.gopro_cloud import GoProCloud, TokenExpired, inbox_files, move_into
from .thumbnails.make import find_font, grab_graded_frames, make_thumbnail

POSTED_KEEP_DAYS = 7


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def _has_api_key() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))


def _age_days(iso: str | None) -> float:
    if not iso:
        return 0.0
    t = datetime.fromisoformat(iso.replace("Z", "+00:00"))
    if t.tzinfo is None:
        t = t.replace(tzinfo=timezone.utc)
    return (datetime.now(timezone.utc) - t).total_seconds() / 86400


class Pipeline:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.db = DB(cfg.work_dir / "moto_shorts.db")
        self.grade = Grade.load(cfg.path("style", "preset"))
        self.status_file = cfg.work_dir / "status.json"
        from .learn import Learner
        self.learner = Learner(self.db)

    # ------------------------------------------------------------------ status
    def set_status(self, **kv) -> None:
        data = self.status()
        data.update(kv)
        self.status_file.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def status(self) -> dict:
        try:
            return json.loads(self.status_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}

    # ------------------------------------------------------------------ ingest
    def ingest(self) -> int:
        raw = self.cfg.sub("raw")
        added = 0
        if (self.cfg.get("ingest", {}) or {}).get("sd_card", True):
            try:
                from .ingest.sdcard import import_from_cards
                n = import_from_cards(self.cfg.path("paths", "inbox_dir"), self.db.imported_before, log)
                if n:
                    log(f"SD card: {n} new video(s) copied")
            except Exception as e:
                log(f"SD card import skipped: {e}")
        for f in inbox_files(self.cfg.path("paths", "inbox_dir")):
            key = f"local:{f.name}:{f.stat().st_size}"
            if self.db.has_source(key):
                continue
            dest = move_into(f, raw)
            info = ff.probe(dest)
            self.db.add_source(key, dest.name, str(dest), info.creation_time, info.duration)
            added += 1
            log(f"inbox: added {dest.name}")
        gcfg = self.cfg["gopro"]
        if gcfg.get("enabled"):
            try:
                cloud = GoProCloud()
                media = cloud.list_videos(int(gcfg.get("only_videos_newer_than_days", 0)),
                                          max_pages=int(gcfg.get("max_pages", 40)))
                new = [m for m in media if not self.db.has_source(f"gopro:{m['id']}")]
                for m in self._download_order(new, int(gcfg.get("max_downloads_per_run", 3))):
                    log(f"GoPro Cloud: downloading {m.get('filename')} ({(m.get('captured_at') or '')[:10]}) ...")
                    path = cloud.download(m["id"], raw)
                    info = ff.probe(path)
                    self.db.add_source(f"gopro:{m['id']}", path.name, str(path), m.get("captured_at"), info.duration)
                    added += 1
                self.set_status(gopro_ok=True, gopro_error=None, gopro_library=len(media), gopro_not_downloaded=len(new))
            except TokenExpired as e:
                log(f"GoPro Cloud: {e}")
                self.set_status(gopro_ok=False, gopro_error=str(e))
            except Exception as e:                       # network etc. - inbox still works
                log(f"GoPro Cloud error: {e}")
                self.set_status(gopro_ok=False, gopro_error=f"{type(e).__name__}: {e}")
        return added

    @staticmethod
    def _download_order(new: list[dict], k: int) -> list[dict]:
        """Alternate between the newest rides and random older ones, so the whole
        library gets used (useful in winter when there's little new footage)."""
        if k <= 0 or not new:
            return []
        newest = sorted(new, key=lambda m: m.get("captured_at") or "", reverse=True)
        picks = newest[: (k + 1) // 2]
        older = [m for m in newest if m not in picks]
        picks += random.sample(older, min(k - len(picks), len(older)))
        return picks

    def ensure_local(self, source_id: int) -> Path:
        """Raw file for a source; re-downloads from GoPro Cloud if it was cleaned up."""
        src = self.db.source(source_id)
        p = Path(src["path"])
        if p.exists():
            return p
        if src["gopro_id"].startswith("gopro:"):
            log(f"re-downloading {src['filename']} from GoPro Cloud")
            p = GoProCloud().download(src["gopro_id"].split(":", 1)[1], self.cfg.sub("raw"))
            self.db.update_source(source_id, path=str(p), added_at=now())
            return p
        raise FileNotFoundError(f"Raw file gone and not in GoPro Cloud: {p}")

    # ------------------------------------------------------------------ analyze
    def analyze_pending(self) -> None:
        for s in self.db.sources("new"):
            try:
                log(f"analyzing {s['filename']} ...")
                video_proxy, wav = make_proxies(s["path"], self.cfg.sub("proxies"))
                a = analyze_audio(wav)
                v = analyze_video(video_proxy)
                t = read_telemetry(s["path"])
                an = combine(a, v, t, s["duration"])
                out = self.cfg.sub("analysis") / f"source_{s['id']}.npz"
                np.savez_compressed(out, duration=an.duration, total=an.total, audio=an.audio, scene=an.scene,
                                    telem=an.telem, quality=an.quality, embeddings=an.embeddings,
                                    onset_times=an.onset_times,
                                    speed=t.speed_kmh, climb=t.climb)
                self.db.update_source(s["id"], status="analyzed", analysis_path=str(out),
                                      lat=t.lat, lon=t.lon, gps_checked=1)
                wav.unlink(missing_ok=True)
                self.bike_check(s["id"], video_proxy)
            except Exception as e:
                log(f"analysis failed for {s['filename']}: {e}")
                self.db.update_source(s["id"], status="failed", error=str(e))
        # retry bike checks that failed earlier (e.g. no internet)
        for s in self.db.sources("analyzed"):
            if s["origin"] == "auto" and not s["bike_check"]:
                proxy = self.cfg.sub("proxies") / f"{Path(s['path']).stem}_proxy.mp4"
                if proxy.exists():
                    self.bike_check(s["id"], proxy)

    def bike_check(self, source_id: int, proxy: Path) -> None:
        """Skip mountain-bike/non-motorcycle videos; mark moments without the bike in view."""
        s = self.db.source(source_id)
        if s["origin"] != "auto" or not _has_api_key():
            return
        n = int(np.clip((s["duration"] or 0) / 20, 8, 30))
        res = check_bike(proxy, s["duration"], self.cfg.sub("proxies") / f"check_{source_id}", n,
                         self.cfg["captions"].get("model", "claude-opus-5-5"))
        if "error" in res:
            log(f"bike check for {s['filename']} failed ({res['error']}) - will retry next run")
            return
        usable = 1 if res["is_motorcycle_ride"] else 0
        self.db.update_source(source_id, bike_check=json.dumps(res), usable=usable)
        if not usable:
            log(f"skipping {s['filename']}: not a motorcycle ride ({res.get('activity')})")
            p = Path(s["path"])
            if s["gopro_id"].startswith("gopro:") and p.exists():
                p.unlink()                       # no need to keep it on disk

    def load_analysis(self, source_id: int) -> tuple[Analysis, dict]:
        d = np.load(self.db.source(source_id)["analysis_path"])
        an = Analysis(float(d["duration"]), d["total"], d["audio"], d["scene"], d["telem"], d["quality"],
                      d["embeddings"], d["onset_times"])
        return an, {"speed": d["speed"], "climb": d["climb"]}

    # ------------------------------------------------------------------ picking
    def _free_candidates(self, min_len: int, max_len: int,
                         loop: bool = False) -> tuple[list[Candidate], dict[int, np.ndarray]]:
        used = self.db.used_ranges()
        uses = self.db.source_use_counts()
        cands, onsets = [], {}
        for s in self.db.sources("analyzed"):
            if s["usable"] == 0 or s["origin"] == "upload":
                continue
            an, _ = self.load_analysis(s["id"])
            check = json.loads(s["bike_check"]) if s["bike_check"] else None
            vis, colors = per_second_factors(check, len(an.total))
            # bike must be in view; beautiful color matters; then the usual sound+scenery score
            an.total = (0.82 * an.total + 0.18 * colors) * vis
            onsets[s["id"]] = an.onset_times
            for c in windows(an, s["id"], min_len, max_len, loop=loop):
                if any(c.start < e + 2 and b < c.end + 2 for b, e in used.get(s["id"], [])):
                    continue
                if float(vis[int(c.start):int(c.end)].mean()) < 0.6:      # mostly no bike visible
                    continue
                c.score -= 0.03 * uses.get(s["id"], 0)                  # alternate between rides
                cands.append(c)
        return cands, onsets

    def pick_shorts(self, k: int) -> list[int]:
        d = self.cfg["daily"]
        lo, hi = int(d["short_min_seconds"]), int(d["short_max_seconds"])
        L = self.learner.preferred_length()                # learned: the length you approve most
        if L:
            lo, hi = max(8, int(L - 3)), max(int(L + 3), 11)
        cands, onsets = self._free_candidates(lo, hi, loop=True)
        cands = self.learner.rerank(cands)                 # learned: moments like the ones you approve
        picks = select(cands, k, self.db.recent_embeddings(), onsets=onsets)
        ids = []
        for c in picks:
            start, end = c.start, c.end
            if c.split is not None:                 # smooth the internal cut (opening stays fixed)
                try:
                    src = self.ensure_local(c.source_id)
                    start, end = best_loop_pair(src, c.start, c.end, c.split,
                                                src_duration=self.db.source(c.source_id)["duration"])
                except Exception as e:
                    log(f"loop smoothing skipped: {e}")
            cid = self.db.add_clip("short", c.source_id, start, end - start, c.score, c.embedding)
            self.db.update_clip(cid, loop_split=c.split)
            self.get_edl(cid)                       # creates the editable clip list
            self._apply_trim_habit(cid)
            ids.append(cid)
            log(f"picked short: source {c.source_id} {start:.1f}-{end:.1f}s, opens at {c.split or start:.1f}s "
                f"(score {c.score:.2f})")
        if len(picks) < k:
            log(f"only {len(picks)} good unused moments left - add more footage")
        return ids

    # ------------------------------------------------------------------ captions
    def _stats_for(self, source_id: int, start: float, dur: float) -> dict:
        src = self.db.source(source_id)
        st: dict = {"duration_s": round(dur)}
        if src["analysis_path"]:
            an, extra = self.load_analysis(source_id)
            s, e = int(start), int(start + dur)
            st.update({"exhaust_intensity_0to1": round(float(an.audio[s:e].mean()), 2),
                       "scenery_0to1": round(float(an.scene[s:e].mean()), 2)})
            if len(extra["speed"]) >= e > s:
                st["avg_speed_kmh"] = round(float(np.mean(extra["speed"][s:e])))
                st["climbing"] = bool(np.mean(extra["climb"][s:e]) > 0.3)
        if src["captured_at"]:
            st["captured"] = src["captured_at"][:16]
        return st

    def _history(self) -> dict:
        return {"hooks": self.db.history("hook"), "titles": self.db.history("title"),
                "words_used": self.db.posted_words() + self.db.history("thumb_word", 30),
                **self.learner.caption_examples()}

    def captions_for(self, frames: list[Path], stats: dict, kind: str) -> CaptionSet:
        if not _has_api_key():
            log("no ANTHROPIC_API_KEY - using placeholder captions")
            h = self._history()
            return fallback_captions(self.cfg["captions"]["hashtag_pool"], kind, "no API key",
                                     h["words_used"], h["hooks"])
        caps = generate_captions(self.cfg, frames, stats, kind, self._history())
        if caps.note:
            log(caps.note)
        return caps

    def _save_captions(self, clip_id: int, caps: CaptionSet) -> None:
        self.db.update_clip(clip_id, captions=caps.to_json(), hook=caps.hooks[0], title=caps.title,
                            description=caps.description, hashtags=caps.hashtags,
                            thumb_word=caps.thumbnail_words[0], captions_note=caps.note or None)

    # ------------------------------------------------------------------ render
    def music_tracks(self) -> list[Path]:
        d = self.cfg.path("style", "music_dir")
        return sorted(p for p in d.glob("*") if p.suffix.lower() in (".mp3", ".wav", ".flac", ".m4a")) if d.exists() else []

    def _music(self, enabled: bool, track: str | None = None) -> Path | None:
        if not enabled:
            return None
        tracks = self.music_tracks()
        chosen = [p for p in tracks if p.name == track]
        return chosen[0] if chosen else (random.choice(tracks) if tracks else None)

    def _loop_split(self, source_id: int, start: float, dur: float, stored: float | None = None) -> float:
        """The opening of the short. Uses the stored split (the best moment) when it's still
        inside the clip; otherwise where the loop is cut: on a throttle hit 40-65% into the clip, so the short opens
        on sound and the hidden cut lands on a sharp moment."""
        if stored is not None and start + 1.5 < stored < start + dur - 1.5:
            return float(stored)
        lo, hi = start + dur * 0.40, start + dur * 0.65
        src = self.db.source(source_id)
        if src["analysis_path"]:
            an, _ = self.load_analysis(source_id)
            hits = an.onset_times[(an.onset_times >= lo) & (an.onset_times <= hi)]
            if len(hits):
                return float(hits[0]) - 0.05
        return start + dur * 0.5

    # ------------------------------------------------------------------ looks
    def _auto_look(self, source_id: int, start: float, dur: float) -> str:
        from .edit.render import sample_frames
        src = self.ensure_local(source_id)
        frames = sample_frames(src, [start + dur * f for f in (0.2, 0.45, 0.7, 0.9)])
        s = self.db.source(source_id)
        claude = None
        if s["bike_check"]:
            chk = json.loads(s["bike_check"])
            if chk.get("times"):
                times = np.array(chk["times"])
                near = [c for t, c in zip(times, chk["colors"]) if start - 30 <= t <= start + dur + 30]
                claude = float(np.mean(near)) if near else None
        return auto_look(frames, claude)

    def grade_for(self, clip, look: str | None = None, strength: float | None = None) -> Grade:
        """The clip's chosen look (or the automatic pick) at its strength."""
        name = look or clip["look"] or clip["look_auto"] or "moody"
        s = strength if strength is not None else (clip["grade_strength"] if clip["grade_strength"] is not None else 1.0)
        return load_look(name, self.cfg).with_strength(s)

    def _ensure_auto_look(self, clip_id: int) -> None:
        clip = self.db.clip(clip_id)
        if clip["look_auto"]:
            return
        try:
            if clip["kind"] == "short" and clip["source_id"]:
                la = self._auto_look(clip["source_id"], clip["start"], clip["duration"])
            else:
                segs = json.loads(clip["segments"] or "[]")
                la = self._auto_look(segs[0]["source_id"], segs[0]["start"], segs[0]["duration"]) if segs else "moody"
        except Exception as e:
            log(f"auto look failed ({e}) - using Moody")
            la = "moody"
        self.db.update_clip(clip_id, look_auto=la)

    # ------------------------------------------------------------------ render
    # ------------------------------------------------------------------ edit lists
    def _build_edl_legacy(self, clip) -> dict:
        """Edit list for videos made before edit lists existed (and the base for new ones)."""
        if clip["kind"] == "short":
            start, end = float(clip["start"]), float(clip["start"] + clip["duration"])
            if clip["loop"]:
                split = self._loop_split(clip["source_id"], start, end - start, clip["loop_split"])
                xf = float(self.cfg["style"].get("loop_crossfade", 0.25))
                clips = [tl.make_clip(clip["source_id"], split, end),
                         tl.make_clip(clip["source_id"], start, split,
                                      transition={"type": "dissolve" if xf > 0 else "cut", "dur": xf or 0.25})]
                edl = tl.make_edl("vertical", clips, loop=True)
            else:
                edl = tl.make_edl("vertical", [tl.make_clip(clip["source_id"], start, end)])
        else:
            segs = json.loads(clip["segments"] or "[]")
            upload = (clip["origin"] or "").startswith("upload")
            layout = "original" if clip["origin"] == "upload_original" else "horizontal"
            clips, part = [], 0
            for s in segs:
                if s.get("teaser"):
                    title = "Teaser"
                else:
                    part += 1
                    title = "" if upload else f"Part {part}"
                clips.append(tl.make_clip(s["source_id"], s["start"], s["start"] + s["duration"], title=title,
                                          fade_in=0.08, fade_out=0.08, framing={"push_in": not upload}))
            edl = tl.make_edl(layout, clips, fades={"in": 0.0 if upload else 1.0, "out": 0.0 if upload else 1.5})
        edl["look"] = clip["look"] or clip["look_auto"]
        edl["strength"] = clip["grade_strength"] if clip["grade_strength"] is not None else 1.0
        edl["music"]["enabled"] = bool(clip["music"])
        edl["hook"]["text"] = clip["hook"] or ""
        edl["hook"]["show"] = clip["kind"] == "short" and bool(self.cfg["captions"].get("show_hook_on_video", True))
        for a, b in json.loads(clip["cuts"] or "[]"):               # old editor cuts -> clip edits
            edl = tl.remove_range(edl, float(a), float(b))
        return edl

    def _apply_trim_habit(self, clip_id: int) -> None:
        """Learned: trim new shorts the way you usually do (saved as an edit you can undo)."""
        th = self.learner.trim_habit()
        if not th:
            return
        edl = self.get_edl(clip_id)
        first, last = edl["clips"][0], edl["clips"][-1]
        if th.get("start") and tl.clip_len(first) - th["start"] > 2:
            edl = tl.trim_clip(edl, first["id"], t_in=first["in"] + th["start"])
        if th.get("end") and tl.clip_len(last) - th["end"] > 2:
            edl = tl.trim_clip(edl, last["id"], t_out=last["out"] - th["end"])
        self.save_edl(clip_id, edl)

    def get_edl(self, clip_id: int) -> dict:
        clip = self.db.clip(clip_id)
        if clip["edl"]:
            return json.loads(clip["edl"])
        edl = self._build_edl_legacy(clip)
        self.db.update_clip(clip_id, edl=json.dumps(edl))
        return edl

    def save_edl(self, clip_id: int, edl: dict, record: bool = True) -> None:
        """Store a new version; the previous one goes on the undo stack."""
        clip = self.db.clip(clip_id)
        if record and clip["edl"]:
            hist = json.loads(clip["edl_history"] or "[]")
            hist.append(json.loads(clip["edl"]))
            self.db.update_clip(clip_id, edl_history=json.dumps(hist[-50:]), edl_redo="[]")
        self.db.update_clip(clip_id, edl=json.dumps(edl), duration=round(tl.total_duration(edl), 2))

    def undo(self, clip_id: int) -> dict | None:
        clip = self.db.clip(clip_id)
        hist = json.loads(clip["edl_history"] or "[]")
        if not hist:
            return None
        redo = json.loads(clip["edl_redo"] or "[]") + [json.loads(clip["edl"])]
        prev = hist.pop()
        self.db.update_clip(clip_id, edl=json.dumps(prev), edl_history=json.dumps(hist), edl_redo=json.dumps(redo[-50:]))
        return prev

    def redo(self, clip_id: int) -> dict | None:
        clip = self.db.clip(clip_id)
        redo = json.loads(clip["edl_redo"] or "[]")
        if not redo:
            return None
        hist = json.loads(clip["edl_history"] or "[]") + [json.loads(clip["edl"])]
        nxt = redo.pop()
        self.db.update_clip(clip_id, edl=json.dumps(nxt), edl_history=json.dumps(hist[-50:]), edl_redo=json.dumps(redo))
        return nxt

    def revert_to_original(self, clip_id: int) -> dict:
        clip = self.db.clip(clip_id)
        hist = json.loads(clip["edl_history"] or "[]")
        if not hist:
            return self.get_edl(clip_id)
        self.save_edl(clip_id, hist[0])
        return hist[0]

    def camera_profile(self, source_id: int) -> str:
        s = self.db.source(source_id)
        cam = s["camera"]
        if not cam:
            try:
                cam = detect_camera(self.ensure_local(source_id))
            except Exception:
                cam = "other"
            self.db.update_source(source_id, camera=cam)
        if s["origin"] == "upload" and cam == "other":
            return "standard"
        return profile_for(cam, self.cfg)

    def clip_grade(self, edl: dict, c: dict) -> Grade:
        """Grade for one clip: camera profile, then its own look/adjustments (else the video's)."""
        look = c.get("look") or edl.get("look") or "moody"
        strength = c.get("strength") if c.get("strength") is not None else edl.get("strength", 1.0)
        g = load_look(look, self.cfg).with_strength(float(strength if strength is not None else 1.0))
        g = apply_profile(g, c.get("camera_profile") or self.camera_profile(c["source_id"]), self.cfg)
        adj = {**(edl.get("adjust") or {}), **(c.get("adjust") or {})}
        return apply_adjustments(g, adj) if adj else g

    def log_decision(self, kind: str, clip_id: int | None, **data) -> None:
        """Remember what you chose (for 'learns from your choices')."""
        try:
            feats = self.clip_features(clip_id) if clip_id else {}
        except Exception:
            feats = {}
        self.db.add_decision(kind, clip_id, data, feats)

    def clip_features(self, clip_id: int) -> dict:
        """What the footage of a video is like (used to learn your preferences)."""
        clip = self.db.clip(clip_id)
        edl = json.loads(clip["edl"]) if clip["edl"] else None
        c0 = edl["clips"][0] if edl else None
        sid = c0["source_id"] if c0 else clip["source_id"]
        if not sid:
            return {}
        t_in, t_out = (c0["in"], c0["out"]) if c0 else (clip["start"], clip["start"] + clip["duration"])
        st = self._stats_for(sid, t_in, t_out - t_in)
        src = self.ensure_local(sid)
        from .edit.render import sample_frames
        frames = sample_frames(src, [t_in + (t_out - t_in) * f for f in (0.25, 0.5, 0.75)])
        if frames:
            px = np.concatenate([f.reshape(-1, 3) for f in frames])
            mx, mn = px.max(axis=1), px.min(axis=1)
            st["saturation"] = round(float(np.mean(np.where(mx > 1e-3, (mx - mn) / np.maximum(mx, 1e-3), 0))), 3)
            st["brightness"] = round(float((px @ np.array([0.2126, 0.7152, 0.0722])).mean()), 3)
            st["warmth"] = round(float((px[:, 0] - px[:, 2]).mean()), 3)
        st["kind"] = clip["kind"]
        st["duration"] = round(float(clip["duration"] or 0), 1)
        return st

    # ------------------------------------------------------------------ render (one path for everything)
    def render_clip(self, clip_id: int, preview: bool = False) -> Path | None:
        """Render a video from its edit list. preview=True: fast 540p check, nothing else changes."""
        clip = self.db.clip(clip_id)
        out_dir = self.cfg.sub("output") / f"{clip['kind']}_{clip_id}"
        out_dir.mkdir(parents=True, exist_ok=True)
        try:
            self._ensure_auto_look(clip_id)
            clip = self.db.clip(clip_id)
            edl = self.get_edl(clip_id)
            if not preview and not clip["look"] and not edl.get("learned_look") and clip["origin"] == "auto":
                try:                                     # learned: the look you'd pick for footage like this
                    lk = self.learner.look_for(self.clip_features(clip_id))
                except Exception:
                    lk = None
                if lk:
                    edl.update(look=lk["look"], strength=lk["strength"], adjust=lk["adjust"], learned_look=True)
                    self.db.update_clip(clip_id, look_auto=lk["look"])
            if not edl.get("look"):
                edl["look"] = clip["look"] or clip["look_auto"] or "moody"
            settings = RenderSettings.from_config(self.cfg)
            font = find_font(self.cfg.path("thumbnails", "font"))
            music = self._music(bool((edl.get("music") or {}).get("enabled")), (edl.get("music") or {}).get("track"))
            norm = lambda src, t0, d, g: normalization_for(src, t0, d, g)  # noqa: E731
            if preview:
                out, _ = tl.render_edl(edl, out_dir / "timeline_preview.mp4", settings, self.ensure_local,
                                       lambda c: self.clip_grade(edl, c), norm, font, out_dir / "work", music, preview=True)
                return out

            # captions (written once, from frames of the first clips)
            frames = []
            for i, c in enumerate(edl["clips"][:4]):
                g = self.clip_grade(edl, c)
                ts = [c["in"] + (c["out"] - c["in"]) * f for f in ((0.3, 0.7) if len(edl["clips"]) < 3 else (0.5,))]
                frames += grab_graded_frames(self.ensure_local(c["source_id"]), ts, out_dir / f"frames{i}", g)
            frames = frames[:4]
            if not clip["captions"]:
                c0 = edl["clips"][0]
                stats = (self._stats_for(c0["source_id"], c0["in"], tl.total_duration(edl)) if clip["kind"] == "short"
                         else {"duration_min": round(tl.total_duration(edl) / 60, 1), "segments": len(edl["clips"])})
                self._save_captions(clip_id, self.captions_for(frames, stats, clip["kind"]))
                clip = self.db.clip(clip_id)
            edl["hook"]["text"] = clip["hook"] or ""
            self.save_edl(clip_id, edl, record=False)

            name = {"short": "youtube_short_4k.mp4", "long": "youtube_long_4k.mp4"}[clip["kind"]]
            if edl["layout"] == "original":
                name = "graded_original.mp4"
            log(f"rendering {clip['kind']} {clip_id}: {len(edl['clips'])} clip(s), {tl.total_duration(edl):.1f}s "
                f"({edl.get('look')} look, {settings.encoder}) ...")
            master, chapters = tl.render_edl(edl, out_dir / name, settings, self.ensure_local,
                                             lambda c: self.clip_grade(edl, c), norm, font, out_dir / "work", music)
            fields: dict = {"base_path": str(master), "master_path": str(master), "status": "rendered", "error": None,
                            "thumb_options": [str(f) for f in frames], "duration": round(tl.total_duration(edl), 2)}
            if clip["kind"] == "short":
                social = render_social(master, out_dir / "social_1080.mp4", settings)
                fields.update(social_path=str(social), instagram_path=str(social), preview_path=str(social),
                              base_preview_path=str(social))
            else:
                prev = render_preview(master, out_dir / "preview.mp4")
                fields.update(preview_path=str(prev), base_preview_path=str(prev))
            if not clip["thumb_path"] or not Path(clip["thumb_path"]).exists() or not clip["thumb_options"]:
                fields["thumb_path"] = str(self._thumbs(frames, clip["thumb_word"] or "RIDE", out_dir,
                                                        frame_index=0 if clip["kind"] == "long" else min(1, len(frames) - 1)))
            if chapters and len(chapters) >= 3:
                desc = (clip["description"] or "").split("\n\n0:00")[0]
                desc += "\n\n" + "\n".join(f"{int(t // 60)}:{int(t % 60):02d} {name}" for t, name in chapters)
                fields["description"] = desc
            self.db.update_clip(clip_id, **fields)
            return master
        except Exception as e:
            log(f"{clip['kind']} {clip_id} failed: {e}")
            if not preview:
                self.db.update_clip(clip_id, status="failed", error=f"{e}\n{traceback.format_exc()[-1500:]}")
            raise

    def render_short_clip(self, clip_id: int) -> None:          # kept for callers
        try:
            self.render_clip(clip_id)
        except Exception:
            pass

    render_long_clip = render_short_clip

    def apply_edit(self, clip_id: int, cuts: list[list[float]]) -> None:
        """Old-style 'remove these ranges' edits, applied to the edit list."""
        edl = self.get_edl(clip_id)
        for a, b in sorted(cuts, reverse=True):
            edl = tl.remove_range(edl, float(a), float(b))
        self.save_edl(clip_id, edl)
        self.render_short_clip(clip_id)

    def trim(self, clip_id: int, start_delta: float, end_delta: float) -> None:
        """Quick trim: move the earliest source start / latest source end of the video."""
        edl = self.get_edl(clip_id)
        clips = edl["clips"]
        first = min(clips, key=lambda c: c["in"])
        last = max(clips, key=lambda c: c["out"])
        dur = self.db.source(first["source_id"])["duration"]
        edl = tl.trim_clip(edl, first["id"], t_in=first["in"] + start_delta, source_duration=dur)
        edl = tl.trim_clip(edl, last["id"], t_out=last["out"] + end_delta, source_duration=dur)
        self.save_edl(clip_id, edl)

    def _thumbs(self, frames: list[Path], word: str, out_dir: Path, frame_index: int = 1) -> Path:
        t = self.cfg["thumbnails"]
        return make_thumbnail(frames[min(frame_index, len(frames) - 1)], word, out_dir / "thumbnail.jpg",
                              self.cfg.path("thumbnails", "font"), float(t.get("letter_spacing", 0.35)),
                              float(t.get("word_height", 0.075)), (1280, 720))

    def rethumb(self, clip_id: int, word: str, frame_index: int) -> None:
        clip = self.db.clip(clip_id)
        frames = [Path(p) for p in json.loads(clip["thumb_options"] or "[]")]
        if not frames:
            return
        p = self._thumbs(frames, word, Path(clip["base_path"] or clip["master_path"]).parent, frame_index=frame_index)
        self.db.update_clip(clip_id, thumb_word=word, thumb_path=str(p))

    # ------------------------------------------------------------------ your own uploads
    def add_upload(self, path: Path, kind: str) -> int:
        """kind 'short': blur layout + grade + all 3 platform exports (your cut kept as-is).
        kind 'long': colour grade, 4K 16:9 for YouTube.
        kind 'original': colour grade only, same size and shape as your file."""
        info = ff.probe(path)
        sid = self.db.add_source(f"upload:{path.name}:{path.stat().st_size}", path.name, str(path),
                                 info.creation_time, info.duration, origin="upload")
        self.db.update_source(sid, status="analyzed")
        if kind == "short":
            cid = self.db.add_clip("short", sid, 0.0, info.duration, 0.0, None)
            self.db.update_clip(cid, origin="upload", loop=0)
        else:
            cid = self.db.add_clip("long", None, 0.0, info.duration, 0.0, None,
                                   [{"source_id": sid, "start": 0.0, "duration": info.duration}])
            self.db.update_clip(cid, origin="upload_original" if kind == "original" else "upload")
        self.get_edl(cid)
        self.render_short_clip(cid)
        return cid

    # ------------------------------------------------------------------ long video (manual)
    def _source_location(self, s) -> tuple[float | None, float | None]:
        if s["gps_checked"]:
            return s["lat"], s["lon"]
        lat = lon = None
        p = Path(s["path"])
        if p.exists():
            try:
                t = read_telemetry(p)
                lat, lon = t.lat, t.lon
            except Exception:
                pass
            self.db.update_source(s["id"], lat=lat, lon=lon, gps_checked=1)
        return lat, lon

    def _local_day(self, iso: str | None) -> str:
        if not iso:
            return "unknown"
        try:
            from zoneinfo import ZoneInfo
            tz = ZoneInfo(self.cfg["paths"].get("timezone", "America/Denver"))
        except Exception:
            tz = timezone.utc
        t = datetime.fromisoformat(iso.replace("Z", "+00:00"))
        if t.tzinfo is None:
            t = t.replace(tzinfo=timezone.utc)
        return t.astimezone(tz).date().isoformat()

    def ride_days(self) -> list[dict]:
        """Ride days = footage from the same local date and the same place (within 15 km)."""
        used = self.db.used_ranges()
        by_day: dict[str, list] = {}
        for s in self.db.sources("analyzed"):
            if s["usable"] == 0 or s["origin"] != "auto" or not s["analysis_path"]:
                continue
            by_day.setdefault(self._local_day(s["captured_at"]), []).append(s)
        groups = []
        for day, sources in by_day.items():
            places: list[dict] = []
            for s in sorted(sources, key=lambda r: r["captured_at"] or ""):
                lat, lon = self._source_location(s)
                home = None
                for pl in places:
                    if lat is None or pl["lat"] is None:
                        if lat is None and pl["lat"] is None:
                            home = pl
                    elif distance_km(lat, lon, pl["lat"], pl["lon"]) <= 15:
                        home = pl
                    if home:
                        break
                if home is None:
                    home = {"lat": lat, "lon": lon, "sources": []}
                    places.append(home)
                home["sources"].append(s)
            for i, pl in enumerate(places):
                good = 0.0
                for s in pl["sources"]:
                    an, _ = self.load_analysis(s["id"])
                    free = np.ones(len(an.total), bool)
                    for b, e in used.get(s["id"], []):
                        free[int(b):int(e) + 1] = False
                    good += float(((an.total >= 0.3) & free).sum())
                where = f"{pl['lat']:.3f}, {pl['lon']:.3f}" if pl["lat"] is not None else "location unknown"
                groups.append({"key": f"{day}#{i}", "day": day, "where": where,
                               "source_ids": [s["id"] for s in pl["sources"]],
                               "videos": len(pl["sources"]), "good_minutes": round(good / 60, 1)})
        return sorted(groups, key=lambda g: g["day"], reverse=True)

    def build_long(self, day_key: str | None = None) -> int | None:
        """One day, one place, chronological - opened by a short teaser of the day's best moment."""
        lcfg = self.cfg["longform"]
        groups = self.ride_days()
        if not groups:
            log("long video: no analyzed rides yet")
            return None
        group = next((g for g in groups if g["key"] == day_key), None) if day_key else None
        group = group or max(groups, key=lambda g: g["good_minutes"])
        ids = set(group["source_ids"])
        cands, onsets = self._free_candidates(int(lcfg["segment_min_seconds"]), int(lcfg["segment_max_seconds"]))
        cands = [c for c in cands if c.source_id in ids]
        if not cands:
            log(f"long video: no unused good footage on {group['day']}")
            return None
        # prefer one GoPro file: the one with the most good footage gets a bonus
        per_src: dict[int, float] = {}
        for c in cands:
            per_src[c.source_id] = per_src.get(c.source_id, 0) + c.score
        main_src = max(per_src, key=per_src.get)
        for c in cands:
            if c.source_id == main_src:
                c.score += 0.05
        target = float(lcfg["target_minutes"]) * 60
        picks: list[Candidate] = []
        for c in select(cands, 60, similarity_limit=0.985, onsets=onsets):
            if sum(p.duration for p in picks) >= target:
                break
            picks.append(c)
        picks.sort(key=lambda c: (self.db.source(c.source_id)["captured_at"] or "", c.start))   # the story, in order
        # teaser: 4 s around the single best second of the chosen footage
        best = max(picks, key=lambda c: c.score)
        an, _ = self.load_analysis(best.source_id)
        seg = an.total[int(best.start):int(best.end)]
        peak = best.start + float(np.argmax(seg)) if len(seg) else best.start
        teaser_len = float(lcfg.get("teaser_seconds", 4))
        segs = [{"source_id": best.source_id, "start": max(peak - 1.0, 0.0), "duration": teaser_len, "teaser": True}]
        segs += [{"source_id": c.source_id, "start": c.start, "duration": c.duration} for c in picks]
        clip_id = self.db.add_clip("long", None, 0, sum(s["duration"] for s in segs),
                                   float(np.mean([c.score for c in picks])), None, segs)
        log(f"long video for {group['day']} ({group['where']}): {len(picks)} segments + teaser")
        self.get_edl(clip_id)
        self.render_long_clip(clip_id)
        return clip_id

    def maybe_build_long(self, force: bool = False, day_key: str | None = None) -> int | None:
        """Kept for compatibility: builds only when asked (or longform.auto: true)."""
        if not force and not self.cfg["longform"].get("auto", False):
            return None
        return self.build_long(day_key)

    # ------------------------------------------------------------------ approve / reject
    def approve(self, clip_id: int) -> dict:
        """Mark as posted (kept 7 days in POSTED), prepare the phone package, optional YouTube API upload."""
        from .publish import youtube
        from .publish.handoff import handoff

        clip = self.db.clip(clip_id)
        tags = json.loads(clip["hashtags"] or "[]")
        result: dict = {}
        if self.cfg["youtube"].get("mode", "manual") == "api":
            try:
                vid = youtube.upload(self.cfg, Path(clip["master_path"]), clip["title"] or clip["hook"],
                                     clip["description"] or "", tags,
                                     Path(clip["thumb_path"]) if clip["thumb_path"] else None, None)
                result["youtube_id"] = vid
                self.db.update_clip(clip_id, youtube_id=vid)
            except Exception as e:
                result["youtube_error"] = str(e)
        if clip["kind"] == "short" and clip["social_path"]:
            folder = handoff(self.cfg.path("paths", "handoff_dir"), clip_id, Path(clip["social_path"]),
                             Path(clip["thumb_path"]) if clip["thumb_path"] else None,
                             clip["hook"] or "", clip["description"] or "", tags,
                             Path(clip["instagram_path"]) if clip["instagram_path"] else None)
            result["handoff"] = str(folder)
            self.db.update_clip(clip_id, handoff_path=str(folder))
        self.db.update_clip(clip_id, status="posted", posted_at=now())
        self.log_decision("approve", clip_id)
        return result

    def _delete_files(self, clip) -> None:
        for p in (clip["master_path"], clip["thumb_path"]):
            if p:
                shutil.rmtree(Path(p).parent, ignore_errors=True)
                break
        out_dir = self.cfg.work_dir / "output" / f"{clip['kind']}_{clip['id']}"
        shutil.rmtree(out_dir, ignore_errors=True)
        if clip["handoff_path"]:
            shutil.rmtree(clip["handoff_path"], ignore_errors=True)
        if clip["origin"] == "upload":                     # your own upload: remove the copied file too
            ids = [clip["source_id"]] if clip["source_id"] else [s["source_id"] for s in json.loads(clip["segments"] or "[]")]
            for sid in ids:
                src = self.db.source(sid)
                if src:
                    Path(src["path"]).unlink(missing_ok=True)

    def reject(self, clip_id: int) -> None:
        """Gone immediately (files deleted); the moment is never suggested again."""
        self.log_decision("reject", clip_id)
        clip = self.db.clip(clip_id)
        self._delete_files(clip)
        self.db.update_clip(clip_id, status="rejected", master_path=None, social_path=None, instagram_path=None,
                            thumb_path=None, thumb_options=None)

    # ------------------------------------------------------------------ cleanup
    def cleanup(self) -> None:
        days = int(self.cfg["paths"].get("cleanup_days", 30))
        # 1. posted for more than 7 days -> removed from the app and the computer
        for c in self.db.clips(("posted",)):
            if _age_days(c["posted_at"]) > POSTED_KEEP_DAYS:
                self._delete_files(c)
                self.db.update_clip(c["id"], status="archived", master_path=None, social_path=None,
                                    instagram_path=None, thumb_path=None, thumb_options=None)
                log(f"removed posted {c['kind']} {c['id']} (older than {POSTED_KEEP_DAYS} days)")
        # 2. downloaded GoPro footage older than N days (still in GoPro Cloud; re-downloaded if needed)
        pending_sources = {c["source_id"] for c in self.db.clips(("pending", "rendered", "failed")) if c["source_id"]}
        for s in self.db.sources():
            p = Path(s["path"])
            if (s["gopro_id"].startswith("gopro:") and p.exists() and _age_days(s["added_at"]) > days
                    and s["id"] not in pending_sources):
                p.unlink()
                log(f"removed raw file {p.name} (older than {days} days, still in GoPro Cloud)")
        # 3. leftover working files older than N days (proxies, failed renders)
        for folder in (self.cfg.sub("proxies"), self.cfg.sub("output")):
            for p in folder.iterdir():
                if _age_days(datetime.fromtimestamp(p.stat().st_mtime, timezone.utc).isoformat()) > days:
                    in_review = any(p.name == f"{c['kind']}_{c['id']}" for c in self.db.clips(("pending", "rendered")))
                    if not in_review:
                        shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)
        # 4. old logs
        logs = self.cfg.work_dir / "logs"
        if logs.exists():
            for p in logs.glob("*.log"):
                if _age_days(datetime.fromtimestamp(p.stat().st_mtime, timezone.utc).isoformat()) > days:
                    p.unlink(missing_ok=True)

    # ------------------------------------------------------------------ daily
    def ran_today(self) -> bool:
        """True if a run already finished today in your time zone."""
        last = self.status().get("last_run_finished")
        if not last:
            return False
        try:
            from zoneinfo import ZoneInfo
            tz = ZoneInfo(self.cfg["paths"].get("timezone", "America/Denver"))
        except Exception:
            tz = timezone.utc
        t = datetime.fromisoformat(last)
        return t.astimezone(tz).date() == datetime.now(tz).date()

    def daily(self) -> None:
        self.set_status(last_run_started=now(), running=True)
        try:
            self.cleanup()
            self.ingest()
            self.analyze_pending()
            waiting = len(self.db.clips(("pending", "rendered"), kind="short"))
            per_day = int(self.cfg["daily"]["shorts_per_day"])
            k = max(per_day - max(waiting - 3 * per_day, 0), 0)      # don't pile up if you're away
            for cid in self.pick_shorts(k):
                self.render_short_clip(cid)
            self.maybe_build_long()            # only if longform.auto: true - otherwise use the dashboard
        finally:
            self.set_status(last_run_finished=now(), running=False)
        log("daily run finished - open the dashboard to review")
