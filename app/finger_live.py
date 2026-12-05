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
from features import (HIST_BUFFER_S, band_edges, history_features, rich_features, shape_features,
                      window_features)

MODELS = Path(__file__).resolve().parent / "models"                 # your local models (gitignored)
SHARED = Path(__file__).resolve().parents[1] / "shared"  # committed: shared/<owner>/models/
LABELS = {0: "still", 1: "FINGER", 2: "other motion", 3: "not sure it is a finger"}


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


def probabilities(clf, x: np.ndarray) -> np.ndarray:
    """clf.predict_proba(x) for ONE row. For a forest, ask the trees directly: scikit-learn's per-call overhead for each
    of 100 trees dominated the model's run time. Same numbers (checked in tests/test_pipeline.py)."""
    trees = getattr(clf, "estimators_", None)
    if trees is None or not hasattr(trees[0], "tree_"):
        return clf.predict_proba(x)[0]
    x32 = np.ascontiguousarray(x, np.float32)
    total = 0.0
    for t in trees:
        v = t.tree_.predict(x32)[0]
        total = total + v / v.sum()
    return total / len(trees)


def decide(m: dict, x: np.ndarray, min_conf: float = 0.0) -> tuple[int, np.ndarray]:
    """Stages 1 and 2 for one feature row (1, n): (0 still / 1 finger / 2 other, which of the 5 fingers move).
    min_conf > 0: stage 1 says "finger" only if its probability is above this, else 3 (not sure). It can only remove
    detections. It cuts false ones during hand-only movement and misses more real ones (experiments/10_hand_data).
    With m["pick_one"], a window judged "finger" always names at least the most likely finger: five independent yes/no
    models otherwise often all said no (experiments/07_model_changes)."""
    first = m["clf1"]
    full = x
    if m.get("stage1_features"):                    # models with extra "which finger" features: stage 1 doesn't see them
        x = full[:, :m["stage1_features"]]
    p1 = int(first.classes_[probabilities(first, x).argmax()]) if m.get("pick_one") else int(first.predict(x)[0])
    active = np.zeros(5, bool)
    if p1 == 1 and min_conf > 0 and probabilities(first, x)[list(first.classes_).index(1)] <= min_conf:
        return 3, active
    if p1 != 1:
        return p1, active
    if not m.get("pick_one"):
        for j, c in enumerate(m["clf2"]):
            active[j] = c is not None and c.predict(x)[0] == 1
        return p1, active
    xf = full[:, m["finger_features_from"]:] if m.get("finger_features_from") else x

    def finger_probability(c):                      # a list = several models whose probabilities are averaged
        if c is None:
            return -1.0
        return float(np.mean([probabilities(one, xf)[1] for one in (c if isinstance(c, list) else [c])]))

    prob = np.array([finger_probability(c) for c in m["clf2"]])
    active = prob > 0.5
    if not active.any() and prob.max() >= 0:
        active[prob.argmax()] = True
    return p1, active


class FingerPredictor:
    def __init__(self, fs: float, path: str | Path | None = None, baseline_s: float = 1.5, rest_tau_s: float = 8.0,
                 mode: str = "pulse", settle_s: float = 1.0, min_conf: float = 0.0):
        import joblib

        self.path = Path(path) if path else latest_model()
        self.m = joblib.load(self.path)
        self.fs = self.m["fs"]                                   # use the TRAINING rate so the features match
        self.window_samples = int(round(self.m["win"] * self.fs))
        self.edges = band_edges(self.fs)
        self.settle_s, self.baseline_s, self.rest_tau_s, self.mode = settle_s, baseline_s, rest_tau_s, mode
        self.min_conf = min_conf
        self.curl = None
        if mode == "position":          # experimental: a separate network estimates each finger's curl (curl_net.py)
            from curl_net import CurlNet
            path = MODELS / f"curl_{self.m.get('subject', 'jay')}.npz"
            if not path.exists():
                raise SystemExit(f"--finger-mode position needs {path.name} in app/models/ "
                                 "(made by experiments/14_stage3/e10_export.py)")
            self.curl = CurlNet(path)
        self.reset()

    def reset(self):
        self.segs = []
        self.recent_curl = []   # position mode: the last three estimates, averaged (0.3 s)
        self.buffer = None      # last HIST_BUFFER_S seconds of samples, for models with history features
        self.t_settle = 0.0     # sample time skipped while the hand settles
        self.t_base = 0.0       # sample time collected for the still baseline
        self.base_sig = self.base_feat = None
        self.x = None           # features of the last prediction (for finger_calib.py)
        self.pos = np.full(5, 0.5)
        self.t_last = None      # wall clock, only used when the caller doesn't pass dt
        self.p1, self.active = 0, np.zeros(5, bool)

    def _features(self, seg: np.ndarray, hist: np.ndarray | None = None) -> np.ndarray:
        f = window_features(seg, self.fs, self.edges)
        if self.m["rich"]:
            f = np.hstack([f, rich_features(seg - self.base_sig)])
        if self.m.get("shape"):
            f = np.hstack([f, shape_features(seg, self.base_sig)])
        if self.m.get("history"):
            hist = self.buffer if hist is None else hist
            f = np.hstack([f, history_features(hist, self.fs, [len(hist)])[0]])
        return f

    def predict(self, window: np.ndarray, dt: float | None = None) -> np.ndarray:
        """dt: sample time since the previous call (the app passes it, so live matches training and replays
        behave the same at any speed). Without it the wall clock is used."""
        seg = np.asarray(window, float)[-self.window_samples:]
        if dt is None:
            now = time.perf_counter()
            dt = 0.1 if self.t_last is None else now - self.t_last
            self.t_last = now
        if self.m.get("history"):          # grow our own history: append only the samples that are new since last time
            if self.buffer is None:
                self.buffer = seg.copy()
            else:
                new = min(len(seg), max(1, int(round(dt * self.fs))))
                self.buffer = np.vstack([self.buffer, seg[-new:]])[-int(HIST_BUFFER_S * self.fs):]
        if self.base_feat is None:                               # learning the still baseline
            if self.t_settle + dt <= self.settle_s:              # hand still settling: don't learn from this
                self.t_settle += dt
                return self.pos.copy()
            self.t_settle = self.settle_s
            self.segs.append((seg, self.buffer))
            self.t_base += dt
            if self.t_base >= self.baseline_s and len(self.segs) >= 5:
                self.base_sig = np.median(np.vstack([s for s, _ in self.segs]), axis=0)
                self.base_feat = np.median([self._features(s, h) for s, h in self.segs], axis=0)
                self.segs = []
            return self.pos.copy()

        dt = min(0.2, dt)
        x = (self._features(seg) - self.base_feat)[None, :]
        self.x = x                                          # kept for the calibration step (finger_calib.py)
        self.p1, self.active = decide(self.m, x, self.min_conf)
        if self.mode == "integrate":
            xr = x[:, :self.m.get("reg_features") or x.shape[1]]  # stage 3 may use fewer features than stages 1-2
            for j in np.flatnonzero(self.active):
                r = self.m["reg3"][j]
                if r is not None:
                    self.pos[j] += float(r.predict(xr)[0]) * dt / self.m["win"]
        if self.mode == "position":     # curl network for all five; stages 1-2 only decide which fingers are coloured
            self.recent_curl = (self.recent_curl + [self.curl.predict(seg, self.base_sig)])[-3:]
            self.pos = np.clip(0.5 + 0.5 * np.mean(self.recent_curl, axis=0), 0, 1)   # 0.5 rest, 0 fully curled
            return self.pos.copy()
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
