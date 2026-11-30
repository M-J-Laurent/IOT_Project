"""Runs the models saved by train_fingers.py live. Same contract as testing/fingerMotion/live.py:
FingerPredictor(fs).predict(window) -> 5 positions (0 curled .. 0.5 rest .. 1 open).

Features are computed exactly like fingerMotion's features.build_dataset:
  band powers (+ signed 'rich' features on the signal minus the still baseline), minus the median of the still windows.
The still baseline: after the start (and after reset(), i.e. space in the live view) wait 1 s, because the hand is still
settling, then learn from 1.5 s of stillness. The offline features skip that first second too; without the wait, live and
offline finger decisions agreed only 67% of the time on session day2 (experiments/04_live_still_baseline).
Stage 1 (still / finger / other) gates stage 2 (which fingers) which gates stage 3 (how much).
mode "pulse" (default): a finger that stage 2 says is moving bends while it moves and relaxes afterwards - shows
  WHICH finger moves. Use this while stage 3 scores no better than "predict 0" (true with beep-only labels).
mode "integrate": stage 3's position change over a 0.5 s window is applied as a rate (windows overlap):
  change x (time since last call / 0.5 s), so the finger holds its position.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

import glove  # noqa: F401
from features import band_edges, rich_features, window_features

MODELS = Path(__file__).resolve().parent / "models"                 # your local models (gitignored)
SHARED = Path(__file__).resolve().parents[1] / "shared"  # committed: shared/<owner>/models/
LABELS = {0: "still", 1: "FINGER", 2: "other motion"}


def _published(model: Path) -> str:
    """When a shared model was published (from its .json; file times mean nothing after a git checkout)."""
    meta = model.with_suffix(".json")
    return json.loads(meta.read_text()).get("published", "") if meta.exists() else ""


def latest_model() -> Path:
    """Newest local model; if you have none, the most recently published shared one (anyone's)."""
    local = sorted(MODELS.glob("fingers_*.joblib"), key=lambda p: p.stat().st_mtime)
    if local:
        return local[-1]
    shared = sorted(SHARED.glob("*/models/fingers_*.joblib"), key=_published)
    if shared:
        return shared[-1]
    raise SystemExit("No trained finger model in app/models/ or shared/<owner>/models/. "
                     "Run: python train_fingers.py --subject <you>")


class FingerPredictor:
    def __init__(self, fs: float, path: str | Path | None = None, baseline_s: float = 1.5, rest_tau_s: float = 8.0,
                 mode: str = "pulse", settle_s: float = 1.0):
        import joblib

        self.path = Path(path) if path else latest_model()
        self.m = joblib.load(self.path)
        self.fs = self.m["fs"]                                   # use the TRAINING rate so the features match
        self.window_samples = int(round(self.m["win"] * self.fs))
        self.edges = band_edges(self.fs)
        self.settle_s, self.baseline_s, self.rest_tau_s, self.mode = settle_s, baseline_s, rest_tau_s, mode
        self.reset()

    def reset(self):
        self.segs = []
        self.t_settle = 0.0     # sample time skipped while the hand settles
        self.t_base = 0.0       # sample time collected for the still baseline
        self.base_sig = self.base_feat = None
        self.pos = np.full(5, 0.5)
        self.t_last = None      # wall clock, only used when the caller doesn't pass dt
        self.p1, self.active = 0, np.zeros(5, bool)

    def _features(self, seg: np.ndarray) -> np.ndarray:
        f = window_features(seg, self.fs, self.edges)
        if self.m["rich"]:
            f = np.hstack([f, rich_features(seg - self.base_sig)])
        return f

    def predict(self, window: np.ndarray, dt: float | None = None) -> np.ndarray:
        """dt: sample time since the previous call (the app passes it, so live matches training and replays
        behave the same at any speed). Without it the wall clock is used."""
        seg = np.asarray(window, float)[-self.window_samples:]
        if dt is None:
            now = time.perf_counter()
            dt = 0.1 if self.t_last is None else now - self.t_last
            self.t_last = now
        if self.base_feat is None:                               # learning the still baseline
            if self.t_settle + dt <= self.settle_s:              # hand still settling: don't learn from this
                self.t_settle += dt
                return self.pos.copy()
            self.t_settle = self.settle_s
            self.segs.append(seg)
            self.t_base += dt
            if self.t_base >= self.baseline_s and len(self.segs) >= 5:
                self.base_sig = np.median(np.vstack(self.segs), axis=0)
                self.base_feat = np.median([self._features(s) for s in self.segs], axis=0)
                self.segs = []
            return self.pos.copy()

        dt = min(0.2, dt)
        x = (self._features(seg) - self.base_feat)[None, :]
        self.p1 = int(self.m["clf1"].predict(x)[0])
        self.active[:] = False
        if self.p1 == 1:
            for j in range(5):
                c, r = self.m["clf2"][j], self.m["reg3"][j]
                if c is not None and c.predict(x)[0] == 1:
                    self.active[j] = True
                    if r is not None and self.mode == "integrate":
                        self.pos[j] += float(r.predict(x)[0]) * dt / self.m["win"]
        if self.mode == "pulse":                                 # moving fingers bend, the rest relax (~0.15 s)
            target = np.where(self.active, 0.15, 0.5)
            self.pos += (target - self.pos) * (1 - np.exp(-dt / 0.15))
        elif self.p1 == 0:                                       # nothing moving: drift slowly back toward rest
            self.pos += (0.5 - self.pos) * (1 - np.exp(-dt / self.rest_tau_s))
        self.pos = np.clip(self.pos, 0, 1)
        return self.pos.copy()

    @property
    def moving(self) -> bool:
        return self.p1 == 1

    def status(self) -> str:
        if self.base_feat is None:
            return "finger model: learning still baseline - keep hand and fingers still..."
        names = ("thumb", "index", "middle", "ring", "pinky")
        act = ", ".join(n for n, on in zip(names, self.active) if on) or "-"
        return f"finger model ({self.path.stem}): {LABELS.get(self.p1, self.p1)}   moving: {act}"
