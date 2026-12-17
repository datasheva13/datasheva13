"""Learns from your choices (all local, from the `decisions` table).

What it learns, once there is enough data:
  - which moments you approve vs reject      -> re-ranks new clip suggestions
  - how long you like your shorts            -> picks clips around that length
  - how you trim the start / end of shorts   -> applies the same trim to new ones (undo-able)
  - which look/strength/sliders you pick for which kind of footage -> the automatic look
  - the hooks and thumbnail words you pick or write -> examples for Claude's suggestions
Each habit can be switched off in the dashboard; "Reset learning" forgets everything.
"""
from __future__ import annotations

import json
from collections import Counter

import numpy as np

MIN_RERANK = 20         # approve/reject decisions before the re-ranker kicks in
FULL_RERANK = 100       # ...and before it reaches its full (50%) weight
MIN_LENGTH = 8
MIN_TRIMS = 5
MIN_LOOKS = 6

HABITS = {
    "rerank": "Pick clips like the ones you approve",
    "length": "Make shorts the length you prefer",
    "trim": "Pre-trim the start/end like you do",
    "look": "Choose looks the way you do",
    "captions": "Write hooks and words in your style",
}


def _f(d: dict, k: str, default: float = 0.0) -> float:
    try:
        return float(d.get(k, default) or default)
    except (TypeError, ValueError):
        return default


class Learner:
    def __init__(self, db):
        self.db = db

    # -------------------------------------------------------------- settings
    def enabled(self, habit: str) -> bool:
        return self.db.get_pref(f"learn_{habit}", "1") == "1"

    def set_enabled(self, habit: str, on: bool) -> None:
        self.db.set_pref(f"learn_{habit}", "1" if on else "0")

    def reset(self) -> None:
        self.db.clear_decisions()

    def _rows(self, kind: str) -> list[tuple[dict, dict]]:
        out = []
        for r in self.db.decisions(kind):
            try:
                out.append((json.loads(r["data"] or "{}"), json.loads(r["features"] or "{}")))
            except json.JSONDecodeError:
                pass
        return out

    # -------------------------------------------------------------- 1. approve vs reject -> re-rank
    @staticmethod
    def _cand_vec(audio: float, scene: float, duration: float) -> np.ndarray:
        return np.array([audio, scene, duration / 20.0, audio * scene])

    def _rerank_model(self):
        X, y = [], []
        for kind, label in (("approve", 1.0), ("reject", 0.0)):
            for _, f in self._rows(kind):
                if f.get("kind", "short") != "short" or "exhaust_intensity_0to1" not in f:
                    continue
                X.append(self._cand_vec(_f(f, "exhaust_intensity_0to1"), _f(f, "scenery_0to1"), _f(f, "duration", 15)))
                y.append(label)
        n = len(y)
        if n < MIN_RERANK or len(set(y)) < 2:
            return None, n
        X, y = np.array(X), np.array(y)
        mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-6
        Z = (X - mu) / sd
        w, b = np.zeros(Z.shape[1]), 0.0
        for _ in range(400):                            # small logistic regression, L2-regularised
            p = 1 / (1 + np.exp(-(Z @ w + b)))
            g = p - y
            w -= 0.1 * (Z.T @ g / n + 0.05 * w)
            b -= 0.1 * g.mean()
        return (w, b, mu, sd), n

    def rerank(self, cands: list) -> list:
        """Blend the learned preference into each candidate's score (in place)."""
        if not self.enabled("rerank") or not cands:
            return cands
        model, n = self._rerank_model()
        if model is None:
            return cands
        w, b, mu, sd = model
        weight = 0.5 * min(1.0, (n - MIN_RERANK) / (FULL_RERANK - MIN_RERANK) + 0.2)
        for c in cands:
            z = (self._cand_vec(c.audio, c.scene, c.duration) - mu) / sd
            p = float(1 / (1 + np.exp(-(z @ w + b))))       # 0.5 = no opinion
            c.score *= 1 - weight + weight * 2 * p
        return cands

    # -------------------------------------------------------------- 2. preferred length
    def preferred_length(self) -> float | None:
        if not self.enabled("length"):
            return None
        lens = [_f(f, "duration") for _, f in self._rows("approve") if f.get("kind", "short") == "short" and _f(f, "duration") > 3]
        return float(np.median(lens)) if len(lens) >= MIN_LENGTH else None

    # -------------------------------------------------------------- 3. trim habits
    def trim_habit(self) -> dict | None:
        """{"start": seconds removed at the start, "end": seconds removed at the end} of shorts."""
        if not self.enabled("trim"):
            return None
        starts, ends = [], []
        for d, f in self._rows("edit"):
            if d.get("op") != "trim" or f.get("kind", "short") != "short":
                continue
            if d.get("index") == 0 and d.get("t_in") is not None and d.get("old_in") is not None:
                starts.append(float(d["t_in"]) - float(d["old_in"]))
            if d.get("n_clips") and d.get("index") == d["n_clips"] - 1 and d.get("t_out") is not None and d.get("old_out") is not None:
                ends.append(float(d["old_out"]) - float(d["t_out"]))
        out = {}
        if len(starts) >= MIN_TRIMS and np.median(starts) > 0.3:
            out["start"] = round(float(np.median(starts)), 2)
        if len(ends) >= MIN_TRIMS and np.median(ends) > 0.3:
            out["end"] = round(float(np.median(ends)), 2)
        return out or None

    # -------------------------------------------------------------- 4. looks for kinds of footage
    def _look_examples(self) -> list[tuple[np.ndarray, dict]]:
        ex = []
        for d, f in self._rows("look"):
            if "saturation" in f and d.get("look"):
                ex.append((np.array([_f(f, "saturation"), _f(f, "warmth"), _f(f, "brightness")]),
                           {"look": d["look"], "strength": d.get("strength", 1.0), "adjust": d.get("adjust") or {}}))
        for d, f in self._rows("edit"):                  # looks chosen in the timeline (video-wide)
            flds = d.get("fields") or {}
            if d.get("op") == "video" and flds.get("look") and "saturation" in f:
                ex.append((np.array([_f(f, "saturation"), _f(f, "warmth"), _f(f, "brightness")]),
                           {"look": flds["look"], "strength": flds.get("strength", 1.0), "adjust": flds.get("adjust") or {}}))
        return ex

    def look_for(self, features: dict) -> dict | None:
        """The look you'd most likely pick for footage like this (k-nearest past choices)."""
        if not self.enabled("look") or "saturation" not in features:
            return None
        ex = self._look_examples()
        if len(ex) < MIN_LOOKS:
            return None
        X = np.array([e[0] for e in ex])
        sd = X.std(axis=0) + 1e-3
        q = np.array([_f(features, "saturation"), _f(features, "warmth"), _f(features, "brightness")])
        dist = np.sqrt((((X - q) / sd) ** 2).sum(axis=1))
        near = [ex[i][1] for i in np.argsort(dist)[:5]]
        look = Counter(n["look"] for n in near).most_common(1)[0][0]
        same = [n for n in near if n["look"] == look]
        strength = float(np.mean([float(n.get("strength") or 1.0) for n in same]))
        adjust: dict = {}
        for k in {k for n in same for k in (n.get("adjust") or {})}:
            vals = [float(n["adjust"][k]) for n in same if k in (n.get("adjust") or {})]
            if len(vals) >= max(2, len(same) // 2):
                adjust[k] = round(float(np.mean(vals)), 2)
        return {"look": look, "strength": round(strength, 2), "adjust": adjust}

    # -------------------------------------------------------------- 5. caption style
    def caption_examples(self) -> dict:
        if not self.enabled("captions"):
            return {}
        liked_hooks, typed_hooks, words = [], [], []
        for d, _ in self._rows("hook"):
            (typed_hooks if d.get("typed") else liked_hooks).append(d.get("hook", ""))
        for d, _ in self._rows("thumb_word"):
            words.append(d.get("word", ""))
        approved_hooks = set()
        for r in self.db.conn.execute("SELECT hook, captions FROM clips WHERE status IN ('posted','archived')"):
            if r["hook"]:
                approved_hooks.add(r["hook"])
        skipped = []
        for r in self.db.conn.execute("SELECT hook, captions FROM clips WHERE status IN ('posted','archived') AND captions IS NOT NULL"):
            try:
                for h in json.loads(r["captions"]).get("hooks", []):
                    if h != r["hook"] and h not in approved_hooks:
                        skipped.append(h)
            except json.JSONDecodeError:
                pass
        return {"liked_hooks": (typed_hooks[:6] + liked_hooks[:6])[:10], "liked_words": words[:12],
                "skipped_hooks": skipped[:10]}

    # -------------------------------------------------------------- panel
    def insights(self) -> list[dict]:
        out = []
        model, n = self._rerank_model()
        if model is not None:
            w = model[0]
            names = ["exhaust sound", "scenery", "length", "sound + scenery together"]
            top = names[int(np.argmax(np.abs(w)))]
            out.append({"habit": "rerank", "ready": True, "text": f"Learned from {n} approvals/rejections: "
                        f"what matters most to you is {top}."})
        else:
            out.append({"habit": "rerank", "ready": False, "text": f"{n}/{MIN_RERANK} approvals/rejections so far "
                        "before I start picking clips like the ones you approve."})
        L = self.preferred_length() if self.enabled("length") else None
        lens = len([1 for _, f in self._rows("approve") if f.get("kind", "short") == "short"])
        out.append({"habit": "length", "ready": L is not None,
                    "text": f"You prefer shorts around {L:.0f} s." if L else f"{lens}/{MIN_LENGTH} approved shorts before I learn your favourite length."})
        th = self.trim_habit() if self.enabled("trim") else None
        out.append({"habit": "trim", "ready": bool(th),
                    "text": ("You usually trim " + " and ".join(f"{v:.1f} s off the {k}" for k, v in th.items()) + ": new shorts come pre-trimmed (undo in the editor).")
                    if th else "No consistent trimming habit yet."})
        ex = self._look_examples()
        if len(ex) >= MIN_LOOKS:
            fav = Counter(e[1]["look"] for e in ex).most_common(2)
            out.append({"habit": "look", "ready": True, "text": "Your looks: " + ", ".join(f"{k.replace('_', ' ').title()} ({c}×)" for k, c in fav) +
                        ". The automatic look now follows your picks for similar footage."})
        else:
            out.append({"habit": "look", "ready": False, "text": f"{len(ex)}/{MIN_LOOKS} look choices before the automatic look follows your taste."})
        ce = self.caption_examples() if self.enabled("captions") else {}
        k = len(ce.get("liked_hooks", [])) + len(ce.get("liked_words", []))
        out.append({"habit": "captions", "ready": k > 0, "text": f"Using {k} of your hook/word choices as style examples for Claude." if k else "No hook/word choices yet."})
        for o in out:
            o["enabled"] = self.enabled(o["habit"])
            o["title"] = HABITS[o["habit"]]
        return out
