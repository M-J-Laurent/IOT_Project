"""Stage 3 targets, features, models and scores (used by e2 onward)."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter

from common import (FINGERS, HERE, SESSIONS, calib_for, camera_angles, finger_takes, take_offset)

WIN, HOP = 0.5, 0.1
CACHE = HERE / "cache"                       # gitignored
ACTIVE = 0.1                                 # a finger "moves" if its linear curl changes by more than this in a window


def targets_for(r, starts, L) -> dict:
    """Per window (n, 5): T0..T3 changes (positive = straightening), the common movement mask and R (movement size)."""
    ct, ang = camera_angles(r)
    cal = calib_for(r)
    span = np.array([cal[f]["curl"] - cal[f]["rest"] for f in FINGERS])
    rest = (ct > -2.0) & (ct < -0.3)
    zero = np.median(ang[rest], axis=0) if rest.sum() > 5 else np.array([cal[f]["rest"] for f in FINGERS])
    straight = -(median_filter(ang, size=(5, 1), mode="nearest") - zero) / span   # 0 = rest, -1 = full curl
    off, peak = take_offset(r)
    off = float(np.clip(off, -0.3, 0.1)) if peak > 0.4 else 0.0
    pos = r.cam_positions()
    ends = starts + L - 1
    lin = np.stack([np.interp(r.rel, ct, straight[:, j]) for j in range(5)], axis=1)
    lin_t = np.stack([np.interp(r.rel + off, ct, straight[:, j]) for j in range(5)], axis=1)
    pos_t = np.stack([np.interp(r.rel + off, r.rel, pos[:, j]) for j in range(5)], axis=1)
    out = {name: p[ends] - p[starts] for name, p in (("T0", pos), ("T1", pos_t), ("T2", lin), ("T3", lin_t))}
    intended = np.array([f in r.fingers for f in FINGERS])
    out["M"] = np.array([intended & (np.ptp(lin_t[s:e + 1], axis=0) > ACTIVE) for s, e in zip(starts, ends)])
    out["R"] = np.array([np.ptp(lin_t[s:e + 1], axis=0) for s, e in zip(starts, ends)])
    return out


def load(tag: str) -> dict:
    """All windows of a session: 88 features as the app computes them, the targets, and the raw window signals."""
    from features import build_dataset

    CACHE.mkdir(exist_ok=True)
    path = CACHE / f"{tag}.npz"
    if path.exists():
        return dict(np.load(path))
    parts: dict = {}
    for k, r in enumerate(finger_takes(tag)):
        ds = build_dataset([r], WIN, HOP, "cam", 0.15, rich=True)
        L, hop = int(round(WIN * r.fs)), max(1, int(round(HOP * r.fs)))
        starts = np.arange(0, len(r.t) - L + 1, hop)
        late = r.t[starts] - r.t[0] >= 3.0
        sig = np.hstack([r.acc, r.gyr])
        base = np.median(sig[r.rest_mask], axis=0)
        raw = np.stack([np.stack([np.interp(np.linspace(s, s + L - 1, 216), np.arange(s, s + L),
                                            sig[s:s + L, c] - base[c]) for c in range(6)]) for s in starts])
        item = dict(targets_for(r, starts, L), X=ds.X[:, :88], raw=raw.astype(np.float32), take=np.full(len(starts), k))
        for key, v in item.items():
            parts.setdefault(key, []).append(v[late])
    out = {k: np.concatenate(v) for k, v in parts.items()}
    np.savez_compressed(path, **out)
    return out


def wave_features(raw: np.ndarray, parts: int = 8) -> np.ndarray:
    """What happened WHEN inside the window (the 88 features mostly forget that): per axis, the mean and spread of the
    signal in 8 slices, and its running sum at the end of each slice (for the gyro: how far the board has rotated)."""
    n, c, L = raw.shape
    x = raw * np.r_[np.full(3, 1.0), np.full(3, 0.01)][None, :, None]
    step = L // parts
    cut = x[:, :, :step * parts].reshape(n, c, parts, step)
    running = np.cumsum(x, axis=2)[:, :, step - 1::step][:, :, :parts] / L
    return np.hstack([cut.mean(axis=3).reshape(n, -1), cut.std(axis=3).reshape(n, -1), running.reshape(n, -1)])


def features_of(d: dict, kind: str) -> np.ndarray:
    if kind == "base":
        return d["X"]
    if kind == "waveonly":
        return wave_features(d["raw"])
    return np.hstack([d["X"], wave_features(d["raw"])])


def make_model(kind: str):
    from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVR

    if kind == "hgb":
        return HistGradientBoostingRegressor(max_iter=80, max_depth=4, learning_rate=0.1, random_state=0)
    if kind == "hgb-slow":
        return HistGradientBoostingRegressor(max_iter=200, max_depth=3, learning_rate=0.03, min_samples_leaf=60,
                                             l2_regularization=1.0, random_state=0)
    if kind == "et":
        return ExtraTreesRegressor(n_estimators=100, min_samples_leaf=5, max_features=0.3, n_jobs=1, random_state=0)
    if kind == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=100.0))
    if kind == "svr":
        return make_pipeline(StandardScaler(), SVR(C=0.3, epsilon=0.05))
    return make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1.0, max_iter=600, random_state=0))


def run_session(test: str, target: str = "T3", feats: str = "base", model: str = "hgb", score_on: str | None = None) -> dict:
    """Train on the other sessions' moving windows, predict the test session's. One model per finger.
    target "R" is the SIZE of the movement (no direction). model "a+b" averages two models' predictions."""
    train = [load(t) for t in SESSIONS if t != test]
    te = load(test)
    Xtr = np.vstack([features_of(d, feats) for d in train])
    Y = np.vstack([d[target] for d in train])
    M = np.vstack([d["M"] for d in train])
    Xte = features_of(te, feats)
    pred, mean = np.zeros((len(Xte), 5)), np.zeros(5)
    for j in range(5):
        pred[:, j] = np.mean([make_model(m).fit(Xtr[M[:, j]], Y[M[:, j], j]).predict(Xte)
                              for m in model.split("+")], axis=0)
        mean[j] = Y[M[:, j], j].mean()
    return dict(pred=pred, y=te[score_on or target], M=te["M"], mean=mean)


def scores(parts: dict) -> dict:
    """Pooled over the test sessions, then averaged over fingers.
    nmse: squared error / variance of the answers (1 = no better than always saying the average; target < 0.05).
    corr: correlation. direction: share with the right sign, for changes bigger than 0.1 (0.5 = coin flip)."""
    nmse, corr, direction = [], [], []
    for j in range(5):
        y = np.concatenate([p["y"][p["M"][:, j], j] for p in parts.values()])
        yp = np.concatenate([p["pred"][p["M"][:, j], j] for p in parts.values()])
        nmse.append(np.mean((yp - y) ** 2) / np.var(y))
        corr.append(np.corrcoef(yp, y)[0, 1] if yp.std() > 0 else 0.0)
        big = np.abs(y) > 0.1
        direction.append(np.mean(np.sign(yp[big]) == np.sign(y[big])))
    by_session = {}
    for t, p in parts.items():
        v = [np.mean((p["pred"][p["M"][:, j], j] - p["y"][p["M"][:, j], j]) ** 2) / np.var(p["y"][p["M"][:, j], j])
             for j in range(5)]
        by_session[t] = round(float(np.mean(v)), 3)
    return dict(nmse=float(np.mean(nmse)), corr=float(np.mean(corr)), direction=float(np.mean(direction)),
                nmse_per_finger=[round(float(v), 2) for v in nmse], by_session=by_session)


def report(name: str, parts: dict, direction: bool = True) -> dict:
    s = scores(parts)
    line = (f"{name:44s} NMSE {s['nmse']:.3f}  corr {s['corr']:.2f}  "
            + (f"direction {s['direction']:.0%}  " if direction else "")
            + f"per finger {s['nmse_per_finger']}  by session {s['by_session']}")
    print(line, flush=True)
    with (HERE / "results.txt").open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    return s
