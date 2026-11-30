"""One scoring harness for every overnight idea (see LOG.md and SUMMARY.md).

Data: jay, takes rated usable, sessions main, day2, day3, day4, day5. Leave one SESSION out: train on the other four.
Gavin's sessions and the live camera-test runs are NOT used here (they are confirmation / final checks).

Metrics (windows from 3 s into each take):
  top1       5-way "which finger" accuracy on windows where exactly one finger moves (balanced over fingers; the most
             probable finger, whatever the thresholds). Guessing = 0.20. Mean over test sessions main, day2, day3.
  take_top1  the same after adding up the probabilities over all of a take's moving windows
  f1         mean per-finger F1 of the final decision (stage 1 gate + threshold + "pick one"), same sessions
  moved_f1   "is a finger moving" (all five test sessions pooled)
  hand_fp    share of hand-only windows where a finger is reported
  still_fp   share of still windows where a finger is reported
  *_rot      top1 / f1 when the test take is ROTATED by 10 degrees after its still start: the hand settled into a
             different pose after the "still" reference was learned (what a long live session does)
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from scipy import signal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "testing" / "fingerMotion"))

import features as FT  # noqa: E402
from dataio import DATA, load_all  # noqa: E402
import quality  # noqa: E402

warnings.filterwarnings("ignore")
SESSIONS = ("main", "day2", "day3", "day4", "day5")
WHICH = ("main", "day2", "day3")
CACHE = Path(os.environ.get("OVERNIGHT_CACHE",
                            r"C:\Users\jayzs\AppData\Local\Temp\claude\bebc777fa99757ba\286be796-1403-4378-83fe-bdbdf711c7c2\scratchpad\ovn_cache"))
RESULTS = HERE / "results" / "results.jsonl"
WORKERS = 12
WIN, HOP = 0.5, 0.1
ROT_DEG = 10.0


# ----------------------------------------------------------------------------- takes
def raw_takes(subject="jay", root=DATA, tags=SESSIONS) -> list[dict]:
    """Every usable take as plain arrays + per-window labels (computed once, cached)."""
    key = CACHE / f"raw_{subject}_{'-'.join(tags)}.npy"
    if key.exists():
        return list(np.load(key, allow_pickle=True))
    out = []
    for tag in tags:
        for r in quality.usable(load_all(root, [subject], [tag]))[0]:
            ds = FT.build_dataset([r], WIN, HOP, "cam", 0.15, rich=False)
            L, hop = int(round(WIN * r.fs)), max(1, int(round(HOP * r.fs)))
            starts = np.arange(0, len(r.t) - L + 1, hop)
            out.append(dict(tag=tag, name=r.name, kind=r.kind, fs=r.fs, sig=np.hstack([r.acc, r.gyr]),
                            rest=r.rest_mask.copy(), t=r.t - r.t[0], fingers=sorted(r.fingers), starts=starts, L=L,
                            y1=ds.y1, A=ds.A, late=r.t[starts] - r.t[0] >= 3.0,
                            still=np.array([r.rest_mask[s:s + L].all() for s in starts])))
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(key, np.array(out, dtype=object), allow_pickle=True)
    return out


def rotation(seed: int, deg: float) -> np.ndarray:
    rng = np.random.default_rng(seed)
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    a = np.radians(deg)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def rotate(sig: np.ndarray, R: np.ndarray) -> np.ndarray:
    return np.hstack([sig[:, :3] @ R.T, sig[:, 3:] @ R.T])


def rotated_after_rest(take: dict) -> np.ndarray:
    """The take as if the hand settled 10 degrees away after the still start (blended in over 0.3 s from 2.9 s)."""
    seed = int(hashlib.md5(take["name"].encode()).hexdigest()[:8], 16)
    w = np.clip((take["t"] - 2.9) / 0.3, 0, 1)[:, None]
    return (1 - w) * take["sig"] + w * rotate(take["sig"], rotation(seed, ROT_DEG))


# ----------------------------------------------------------------------------- feature sets
def windows(take):
    return [(s, s + take["L"]) for s in take["starts"]]


def still_base(take, sig):
    return np.median(sig[take["rest"]], axis=0)


def f_band(take, sig):
    edges = FT.band_edges(take["fs"])
    return np.array([FT.window_features(sig[a:b], take["fs"], edges) for a, b in windows(take)])


def f_signed(take, sig):
    sb = sig - still_base(take, sig)
    return np.array([FT.rich_features(sb[a:b]) for a, b in windows(take)])


def f_shape(take, sig):
    base = still_base(take, sig)
    return np.array([FT.shape_features(sig[a:b], base) for a, b in windows(take)])


def f_signed_nomean(take, sig):          # without the 6 "where is gravity now vs the still start" numbers
    return f_signed(take, sig)[:, 6:]


def f_signed_relative(take, sig):        # std and axis correlations only (nothing relative to the still start)
    return f_signed(take, sig)[:, 12:]


def highpass(take, sig, hz=1.0):
    sos = signal.butter(2, hz, "highpass", fs=take["fs"], output="sos")
    return signal.sosfilt(sos, sig - sig[:1], axis=0)       # causal: usable live


def f_signed_hp(take, sig):              # signed features of the high-passed signal: gravity and slow pose removed
    h = highpass(take, sig)
    return np.array([FT.rich_features(h[a:b]) for a, b in windows(take)])


def f_signed_trail(take, sig):           # reference = median of the 3 s before each window, not the still start
    fs = take["fs"]
    out = []
    for a, b in windows(take):
        ref = sig[max(0, a - int(3 * fs)):b]
        out.append(FT.rich_features(sig[a:b] - np.median(ref, axis=0)))
    return np.array(out)


COV_BANDS = ((1, 4), (4, 10), (10, 25), (25, 50), (50, 100), (100, 190))


def f_cov(take, sig):
    """Per frequency band: how the 6 axes move TOGETHER (log of the 6x6 covariance matrix, 21 numbers per band).
    Causal band-pass, so it works live. This keeps the between-axis phase/mixing that band powers throw away."""
    fs, W = take["fs"], []
    scale = np.r_[np.full(3, 1.0), np.full(3, 0.01)]       # g vs deg/s: put both on a similar scale
    x = (sig - sig[:1]) * scale
    iu = np.triu_indices(6)
    weight = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))
    for lo, hi in COV_BANDS:
        y = signal.sosfilt(signal.butter(2, (lo, min(hi, 0.45 * fs)), "bandpass", fs=fs, output="sos"), x, axis=0)
        feats = []
        for a, b in windows(take):
            C = np.cov(y[a:b].T) + 1e-9 * np.eye(6)
            w, V = np.linalg.eigh(C)
            logC = (V * np.log(np.maximum(w, 1e-12))) @ V.T
            feats.append(logC[iu] * weight)
        W.append(np.array(feats))
    return np.hstack(W)


def f_rocket(take, sig, n_kernels=420, seed=7):
    """MiniRocket-style: many small fixed random filters over the high-passed 6 channels at several time scales; the
    feature is the share of the window where the filter output exceeds a fixed level."""
    h = highpass(take, sig) * np.r_[np.full(3, 10.0), np.full(3, 0.1)]
    rng = np.random.default_rng(seed)
    idx = [(a, b) for a, b in windows(take)]
    a_i = np.array([a for a, _ in idx])
    b_i = np.array([b for _, b in idx])
    out = np.empty((len(idx), n_kernels))
    for k in range(n_kernels):
        dil = int(rng.choice([1, 2, 4, 8, 16]))
        weights = -np.ones(9)
        weights[rng.choice(9, 3, replace=False)] = 2.0
        mix = np.zeros(6)
        chans = rng.choice(6, int(rng.integers(1, 4)), replace=False)
        mix[chans] = rng.choice([-1.0, 1.0], len(chans))
        kernel = np.zeros(8 * dil + 1)
        kernel[::dil] = weights
        y = signal.lfilter(kernel, [1.0], h @ mix)
        bias = rng.choice([-1, 1]) * rng.exponential(0.12)
        c = np.r_[0, np.cumsum(y > bias)]
        out[:, k] = (c[b_i] - c[a_i]) / (b_i - a_i)
    return out


FEATURES = {"band": f_band, "signed": f_signed, "shape": f_shape, "signed_nomean": f_signed_nomean,
            "signed_rel": f_signed_relative, "signed_hp": f_signed_hp, "signed_trail": f_signed_trail, "cov": f_cov,
            "rocket": f_rocket}
CURRENT = ("band", "signed", "shape")


def normalise(take, F):
    return F - np.median(F[take["still"]], axis=0) if take["still"].sum() >= 3 else F


def feature_block(takes, name, mode="clean", cache_tag="jay") -> list[np.ndarray]:
    """Per take: normalised features of one set. mode: clean | rot (rotated after rest) | augN (whole take rotated)."""
    path = CACHE / f"feat_{cache_tag}_{name}_{mode}.npy"
    if path.exists():
        return list(np.load(path, allow_pickle=True))
    out = []
    for t in takes:
        sig = t["sig"]
        if mode == "rot":
            sig = rotated_after_rest(t)
        elif mode.startswith("aug"):        # as if the board sat slightly differently for the whole take
            k = int(mode[3:])
            seed = int(hashlib.md5(f"{t['name']}-{k}".encode()).hexdigest()[:8], 16)
            sig = rotate(sig, rotation(seed, float(np.random.default_rng(seed).uniform(4, 18))))
        out.append(np.nan_to_num(normalise(t, FEATURES[name](t, sig))).astype(np.float32))
    arr = np.empty(len(out), dtype=object)
    for i, x in enumerate(out):
        arr[i] = x
    np.save(path, arr, allow_pickle=True)
    return out


def _build(job):
    name, mode, tag = job
    feature_block(raw_takes(), name, mode, tag)
    return job


def build_cache(names, modes=("clean", "rot")):
    raw_takes()
    jobs = [(n, m, "jay") for n in names for m in modes if not (CACHE / f"feat_jay_{n}_{m}.npy").exists()]
    if jobs:
        with ProcessPoolExecutor(min(WORKERS, len(jobs))) as pool:
            for j in pool.map(_build, jobs):
                print("features ready:", j[0], j[1], flush=True)


def matrix(takes, names, mode, select, late_only=False, cache_tag="jay"):
    blocks = [feature_block(takes, n, mode, cache_tag) for n in names]
    rows = []
    for i in select:
        X = np.hstack([b[i] for b in blocks])
        rows.append(X[takes[i]["late"]] if late_only else X)
    return np.concatenate(rows)


def labels(takes, key, select, late_only=False):
    return np.concatenate([takes[i][key][takes[i]["late"]] if late_only else takes[i][key] for i in select])


# ----------------------------------------------------------------------------- models
def make(kind: str, seed: int = 0):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression, RidgeClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    name, _, arg = kind.partition(":")
    if name == "et":
        trees, leaf, mf = (arg or "100,5,sqrt").split(",")
        return ExtraTreesClassifier(n_estimators=int(trees), min_samples_leaf=int(leaf),
                                    max_features=mf if mf == "sqrt" else float(mf), random_state=seed, n_jobs=1)
    if name == "rf":
        return RandomForestClassifier(n_estimators=150, min_samples_leaf=5, max_features="sqrt", random_state=seed, n_jobs=1)
    if name == "hgb":
        return HistGradientBoostingClassifier(max_iter=int(arg or 80), max_depth=4, learning_rate=0.08, random_state=seed)
    if name == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(C=float(arg or 0.03), max_iter=3000))
    if name == "lda":
        return make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))
    if name == "svm":
        return make_pipeline(StandardScaler(), SVC(C=float(arg or 1.0), gamma="scale", probability=True,
                                                   random_state=seed, cache_size=600))
    if name == "mlp":
        return make_pipeline(StandardScaler(), MLPClassifier((128, 64), alpha=1e-2, batch_size=256, max_iter=60,
                                                             early_stopping=True, random_state=seed))
    raise ValueError(kind)


def proba(clf, X, n_classes):
    out = np.zeros((len(X), n_classes))
    out[:, clf.classes_.astype(int)] = clf.predict_proba(X)
    return out


def fit_predict(cfg: dict, takes, train_ids, test_ids, test_mode, cache_tag="jay"):
    """(p1: n x 3 stage-1 probabilities, pf: n x 5 finger probabilities) for the late windows of the test takes.
    cfg: features (list), model (kind or list of kinds -> averaged), aug (int copies), fingers ('binary' | 'multi')."""
    feats = list(cfg.get("features", CURRENT))
    kinds = cfg.get("model", "et")
    kinds = [kinds] if isinstance(kinds, str) else list(kinds)
    modes = ["clean"] + [f"aug{k + 1}" for k in range(cfg.get("aug", 0))]
    X = np.concatenate([matrix(takes, feats, m, train_ids, cache_tag=cache_tag) for m in modes])
    y1 = np.tile(labels(takes, "y1", train_ids), len(modes))
    A = np.tile(labels(takes, "A", train_ids), (len(modes), 1))
    Xt = matrix(takes, feats, test_mode, test_ids, late_only=True, cache_tag=cache_tag)
    sub = cfg.get("subsample", 1)
    if sub > 1:
        X, y1, A = X[::sub], y1[::sub], A[::sub]
    p1 = np.zeros((len(Xt), 3))
    pf = np.zeros((len(Xt), 5))
    fin = y1 == 1
    gate = cfg.get("gate_features")         # stage 1 ("is it a finger") may use its own features and model
    if gate:
        G = np.concatenate([matrix(takes, list(gate), m, train_ids, cache_tag=cache_tag) for m in modes])[::sub]
        Gt = matrix(takes, list(gate), test_mode, test_ids, late_only=True, cache_tag=cache_tag)
        p1 = proba(make(cfg.get("gate_model", "et"), cfg.get("seed", 0)).fit(G, y1), Gt, 3)
    for kind in kinds:
        seed = cfg.get("seed", 0)
        if not gate:
            p1 += proba(make(kind, seed).fit(X, y1), Xt, 3) / len(kinds)
        if cfg.get("fingers", "binary") == "multi":
            # one 6-way choice among the finger sets that exist in training: each single finger, or all five
            single = fin & (A.sum(axis=1) == 1)
            every = fin & (A.sum(axis=1) == 5)
            sel = single | every
            y = np.where(A[sel].sum(axis=1) == 5, 5, A[sel].argmax(axis=1))
            q = proba(make(kind, seed).fit(X[sel], y), Xt, 6)
            pf += (q[:, :5] + q[:, 5:6]) / len(kinds)
        else:
            for j in range(5):
                pf[:, j] += proba(make(kind, seed).fit(X[fin], A[fin, j]), Xt, 2)[:, 1] / len(kinds)
    return p1, pf


# ----------------------------------------------------------------------------- scoring
def smooth(p, take_ids, k):
    """Causal moving average over the last k windows of the same take (live-usable, adds ~k*0.1/2 s of lag)."""
    if k <= 1:
        return p
    out = np.empty_like(p)
    for t in np.unique(take_ids):
        m = np.flatnonzero(take_ids == t)
        c = np.vstack([np.zeros(p.shape[1]), np.cumsum(p[m], axis=0)])
        hi = np.arange(1, len(m) + 1)
        lo = np.maximum(hi - k, 0)
        out[m] = (c[hi] - c[lo]) / (hi - lo)[:, None]
    return out


def decide(p1, pf):
    moving = p1.argmax(axis=1) == 1
    act = (pf > 0.5) & moving[:, None]
    none = moving & ~act.any(axis=1)
    act[none, pf[none].argmax(axis=1)] = True
    return moving, act


def session_scores(takes, ids, p1, pf, smooth_k=1):
    """Metrics for one test session."""
    from sklearn.metrics import f1_score

    take_id = np.concatenate([np.full(takes[i]["late"].sum(), i) for i in ids])
    kind = np.concatenate([np.full(takes[i]["late"].sum(), takes[i]["kind"]) for i in ids])
    y1, A = labels(takes, "y1", ids, True), labels(takes, "A", ids, True).astype(bool)
    if smooth_k > 0:                      # negative: average only the finger probabilities, not the "is it a finger" gate
        p1 = smooth(p1, take_id, smooth_k)
    pf = smooth(pf, take_id, abs(smooth_k))
    moving, act = decide(p1, pf)
    out = {}
    one = (y1 == 1) & (A.sum(axis=1) == 1)
    if one.any():
        truth = A[one].argmax(axis=1)
        pick = pf[one].argmax(axis=1)
        out["top1"] = float(np.mean([(pick[truth == j] == j).mean() for j in range(5) if (truth == j).any()]))
        hits = []
        for t in np.unique(take_id[one]):
            m = one & (take_id == t)
            if len(takes[t]["fingers"]) == 1:
                hits.append(A[m].argmax(axis=1)[0] == pf[m].sum(axis=0).argmax())
        out["take_top1"] = float(np.mean(hits)) if hits else float("nan")
        since = np.concatenate([takes[i]["t"][takes[i]["starts"] + takes[i]["L"] - 1][takes[i]["late"]]
                                - takes[i]["t"][takes[i]["rest"]].max() for i in ids])
        early = one & (since < 1.5)
        if early.any():
            tr, pk = A[early].argmax(axis=1), pf[early].argmax(axis=1)
            out["top1_onset"] = float(np.mean([(pk[tr == j] == j).mean() for j in range(5) if (tr == j).any()]))
        out["f1"] = float(np.mean([f1_score(A[:, j], act[:, j], zero_division=0) for j in range(5)]))
        out["exact"] = float((act[y1 == 1] == A[y1 == 1]).all(axis=1).mean())
    out["counts"] = dict(
        hand=[int(act[kind == "hand"][y1[kind == "hand"] != 0].any(axis=1).sum()), int(((kind == "hand") & (y1 != 0)).sum())],
        still=[int(act[y1 == 0].any(axis=1).sum()), int((y1 == 0).sum())],
        moved=[int((moving & (y1 == 1)).sum()), int((moving & (y1 != 1)).sum()), int((~moving & (y1 == 1)).sum())])
    return out


def combine(per: dict) -> dict:
    which = [per[t] for t in WHICH]
    out = {k: float(np.nanmean([w.get(k, np.nan) for w in which])) for k in ("top1", "take_top1", "top1_onset", "f1", "exact")}
    for k in ("hand", "still"):
        n, d = (sum(per[t]["counts"][k][i] for t in per) for i in (0, 1))
        out[f"{k}_fp"] = n / d if d else float("nan")
    tp, fp, fn = (sum(per[t]["counts"]["moved"][i] for t in per) for i in range(3))
    out["moved_f1"] = 2 * tp / max(1, 2 * tp + fp + fn)
    out["per_session_top1"] = {t: round(per[t]["top1"], 3) for t in WHICH}
    out["per_session_f1"] = {t: round(per[t]["f1"], 3) for t in WHICH}
    return out


def split_ids(takes, test_tag, train_tags=None):
    train = [i for i, t in enumerate(takes) if t["tag"] != test_tag and (train_tags is None or t["tag"] in train_tags)]
    return train, [i for i, t in enumerate(takes) if t["tag"] == test_tag]


def _job(args):
    cfg, test_tag, robust = args
    takes = raw_takes()
    train, test = split_ids(takes, test_tag, cfg.get("train_tags"))
    out = {}
    modes = ["clean"] + (["rot"] if robust and test_tag in WHICH else [])
    for mode in modes:
        p1, pf = fit_predict(cfg, takes, train, test, mode)
        out[mode] = (p1.astype(np.float32), pf.astype(np.float32))
    return test_tag, out


def evaluate(name: str, cfg: dict, smooths=(1,), robust=True, pool=None, note="") -> dict:
    """Run the five leave-one-session-out splits for cfg, append to results.jsonl, return the metrics."""
    t0 = time.time()
    feats = list(dict.fromkeys(list(cfg.get("features", CURRENT)) + list(cfg.get("gate_features", ()))))
    modes = ["clean", "rot"] + [f"aug{k + 1}" for k in range(cfg.get("aug", 0))]
    build_cache(feats, modes)
    jobs = [(cfg, t, robust) for t in SESSIONS]
    own = pool is None
    pool = pool or ProcessPoolExecutor(min(WORKERS, len(jobs)))
    try:
        preds = dict(pool.map(_job, jobs))
    finally:
        if own:
            pool.shutdown()
    takes = raw_takes()
    rows = {}
    for k in smooths:
        per = {t: session_scores(takes, split_ids(takes, t)[1], *preds[t]["clean"], smooth_k=k) for t in SESSIONS}
        m = combine(per)
        if robust:
            rot = {t: session_scores(takes, split_ids(takes, t)[1], *preds[t]["rot"], smooth_k=k) for t in WHICH}
            m["top1_rot"] = float(np.mean([rot[t]["top1"] for t in WHICH]))
            m["f1_rot"] = float(np.mean([rot[t]["f1"] for t in WHICH]))
        label = name if k == 1 else f"{name} + smooth{k}"
        rows[label] = m
        RESULTS.parent.mkdir(exist_ok=True)
        with RESULTS.open("a", encoding="utf-8") as f:
            f.write(json.dumps(dict(name=label, cfg=cfg, smooth=k, metrics=m, note=note,
                                    seconds=round(time.time() - t0), when=time.strftime("%H:%M"))) + "\n")
        print(line(label, m), flush=True)
    return rows


HEADER = (f"{'config':52s} {'top1':>6} {'take':>5} {'f1':>6} {'exact':>5} {'moved':>5} {'handFP':>6} {'stillFP':>7} "
          f"{'top1rot':>7} {'f1rot':>6}   top1 per session")


def line(name, m):
    return (f"{name[:52]:52s} onset {m.get('top1_onset', float('nan')):.3f} | {m['top1']:6.3f} {m['take_top1']:5.2f} {m['f1']:6.3f} {m['exact']:5.2f} {m['moved_f1']:5.2f} "
            f"{m['hand_fp']:6.2f} {m['still_fp']:7.2f} {m.get('top1_rot', float('nan')):7.3f} "
            f"{m.get('f1_rot', float('nan')):6.3f}   {m['per_session_top1']}")


# ----------------------------------------------------------------------------- E3: variations on cov
def _bandpassed(take, sig, lo, hi):
    fs = take["fs"]
    x = (sig - sig[:1]) * np.r_[np.full(3, 1.0), np.full(3, 0.01)]
    return signal.sosfilt(signal.butter(2, (lo, min(hi, 0.45 * fs)), "bandpass", fs=fs, output="sos"), x, axis=0)


def _logm_sym(C):
    w, V = np.linalg.eigh(C)
    return (V * np.log(np.maximum(w, 1e-12))) @ V.conj().T


def _vec(M):
    iu = np.triu_indices(len(M))
    return M[iu] * np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))


def _cov_feats(take, sig, bands, long_s=None, whiten=False, lags=()):
    fs, out = take["fs"], []
    for lo, hi in bands:
        y = _bandpassed(take, sig, lo, hi)
        if lags:      # delay embedding: the axes now and a few milliseconds ago, so timing between axes is kept
            parts = [y] + [np.vstack([np.zeros((k, y.shape[1])), y[:-k]]) for k in lags]
            y = np.hstack(parts)
        d = y.shape[1]
        W = None
        if whiten:    # express every window relative to this take's own STILL covariance (a per-wear calibration)
            ref = np.cov(y[take["rest"]].T) + 1e-9 * np.eye(d)
            w, V = np.linalg.eigh(ref)
            W = (V / np.sqrt(np.maximum(w, 1e-12))) @ V.T
        feats = []
        for a, b in windows(take):
            if long_s:
                a = max(0, b - int(long_s * fs))
            C = np.cov(y[a:b].T) + 1e-9 * np.eye(d)
            if W is not None:
                C = W @ C @ W.T + 1e-6 * np.eye(d)
            feats.append(_vec(_logm_sym(C)))
        out.append(np.array(feats))
    return np.hstack(out)


BANDS8 = ((0.7, 2.5), (2.5, 5), (5, 10), (10, 18), (18, 30), (30, 50), (50, 90), (90, 190))
BANDS3 = ((1, 8), (8, 35), (35, 190))


def f_cov8(take, sig):
    return _cov_feats(take, sig, BANDS8)


def f_cov3(take, sig):
    return _cov_feats(take, sig, BANDS3)


def f_cov_white(take, sig):
    return _cov_feats(take, sig, COV_BANDS, whiten=True)


def f_cov_long(take, sig):          # the same numbers over the last 1 s (ending where the 0.5 s window ends)
    return _cov_feats(take, sig, COV_BANDS, long_s=1.0)


def f_cov_short(take, sig):         # and over the last 0.25 s: the sharpest part of a movement
    return _cov_feats(take, sig, COV_BANDS, long_s=0.25)


def f_cov_lag(take, sig):
    return _cov_feats(take, sig, BANDS3, lags=(4, 12))


def f_cross(take, sig):
    """Cross-spectrum per band from the window's own FFT: log of the Hermitian 6x6 matrix, real AND imaginary parts.
    The imaginary part says which axis leads which, which a plain covariance cannot."""
    fs = take["fs"]
    x = sig * np.r_[np.full(3, 1.0), np.full(3, 0.01)]
    L = take["L"]
    f = np.fft.rfftfreq(L, 1 / fs)
    han = np.hanning(L)[:, None]
    iu, il = np.triu_indices(6), np.triu_indices(6, 1)
    out = []
    for a, b in windows(take):
        X = np.fft.rfft((x[a:b] - x[a:b].mean(axis=0)) * han, axis=0)
        row = []
        for lo, hi in COV_BANDS:
            Xb = X[(f >= lo) & (f < min(hi, 0.45 * fs))]
            S = Xb.conj().T @ Xb / L
            S = (S + S.conj().T) / 2 + 1e-9 * np.eye(6)
            M = _logm_sym(S)
            row.append(np.r_[M.real[iu], M.imag[il]])
        out.append(np.concatenate(row))
    return np.array(out)


FEATURES.update({"cov8": f_cov8, "cov3": f_cov3, "cov_white": f_cov_white, "cov_long": f_cov_long,
                 "cov_short": f_cov_short, "cov_lag": f_cov_lag, "cross": f_cross})


# ----------------------------------------------------------------------------- E4: how much history?
def _history(seconds, bands=COV_BANDS, lags=()):
    def f(take, sig):
        return _cov_feats(take, sig, bands, long_s=seconds, lags=lags)

    return f


FEATURES.update({"cov_h0.75": _history(0.75), "cov_h1.5": _history(1.5), "cov_h2": _history(2.0),
                 "cov_h3": _history(3.0), "cov8_h1": _history(1.0, BANDS8), "cov8_h1.5": _history(1.5, BANDS8),
                 "covlag_h1": _history(1.0, BANDS3, (4, 12)), "covlag_h1.5": _history(1.5, BANDS3, (4, 12))})


def run_many(configs: list[tuple[str, dict]], note: str = "", smooths=(1,), workers: int = WORKERS):
    """Evaluate several configurations at once on one process pool (their 5 splits are interleaved)."""
    from concurrent.futures import ThreadPoolExecutor

    for _, cfg in configs:                      # feature caches first, so workers don't build them twice
        feats = list(dict.fromkeys(list(cfg.get("features", CURRENT)) + list(cfg.get("gate_features", ()))))
        build_cache(feats, ["clean", "rot"] + [f"aug{k + 1}" for k in range(cfg.get("aug", 0))])
    with ProcessPoolExecutor(workers) as pool, ThreadPoolExecutor(len(configs)) as threads:
        futures = [threads.submit(evaluate, name, cfg, smooths, True, pool, note) for name, cfg in configs]
        for f in futures:
            try:
                f.result()
            except Exception as e:  # one broken idea must not stop the others
                print("FAILED:", e, flush=True)
