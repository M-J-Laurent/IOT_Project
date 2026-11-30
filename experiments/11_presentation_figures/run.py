#!/usr/bin/env python
"""Every up-to-date number and graph in the presentation, for the CURRENT finger model ("mix": extra trees on 104
features decide IF a finger moves; extra trees + logistic regression on 655 features, incl. 1.5 s of between-axis
history, decide WHICH). Writes numbers.json and figs/*.png here. The sample-rate chart still uses the first design
(104 features, extra trees only): the history features need frequencies that 104 and 208 samples/s cannot hold.

"Unseen session" = train on jay's other sessions, test on one the model never saw (main, day2, day3, day4, day5; takes
rated usable; windows from 3 s into each take). "Which finger" is tested on main, day2 and day3 (day4/day5 have only
hand takes).

Run with the fingerMotion venv:  python experiments/11_presentation_figures/run.py [part ...]
Parts: signals  results  why  tsne  mounts      (default: all)
"""
from __future__ import annotations

import json
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIGS = HERE / "figs"
sys.path.insert(0, str(ROOT / "testing" / "fingerMotion"))

import dsp  # noqa: E402
import quality  # noqa: E402
from dataio import DATA, Recording, load_all  # noqa: E402
import features  # noqa: E402
from features import build_dataset  # noqa: E402
from labels import FINGERS  # noqa: E402

warnings.filterwarnings("ignore")
SESSIONS = ("main", "day2", "day3", "day4", "day5")
FINGER_TEST = ("main", "day2", "day3")
WORKERS = 6
NAVY, GOLD, GREY, INK = "#0b2545", "#c99a1f", "#a9b0ba", "#222222"
plt.rcParams.update({"font.size": 13, "axes.titlesize": 14, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 220, "savefig.bbox": "tight",
                     "legend.frameon": False, "axes.edgecolor": "#b8bec6", "font.family": "Arial"})


def store(key: str, value):
    p = HERE / "numbers.json"
    d = json.loads(p.read_text()) if p.exists() else {}
    d[key] = value
    p.write_text(json.dumps(d, indent=2))


# ----------------------------------------------------------------------------- data
def decimated(r: Recording, k: int) -> Recording:
    """The same take as if the sensor had run k times slower (as in experiments/06_report_figures)."""
    if k == 1:
        return r
    d = Recording.__new__(Recording)
    d.__dict__.update({a: v for a, v in r.__dict__.items() if not a.startswith("_truth")})
    d.t, d.phase, d.nominal, d.rel = r.t[::k], r.phase[::k], r.nominal[::k], r.rel[::k]
    d.acc = signal.decimate(r.acc, k, axis=0, zero_phase=True)
    d.gyr = signal.decimate(r.gyr, k, axis=0, zero_phase=True)
    d.fs = r.fs / k
    d.cam_positions = lambda anchor=True, _r=r, _k=k: (None if (p := _r.cam_positions(anchor)) is None else p[::_k])
    return d


_recs: dict = {}
_sets: dict = {}


def recs(tag):
    if tag not in _recs:
        _recs[tag] = quality.usable(load_all(DATA, ["jay"], [tag]))[0]
    return _recs[tag]


def dataset(tag, win=0.5, k=1, hist=0.0):
    """All windows of a session + a mask of those starting >= 3 s into their take + take kind + camera flag.
    hist > 0 adds the between-axis history features over that many seconds."""
    key = (tag, win, k, hist)
    if key not in _sets:
        if hist:
            features.HIST_S = hist
        parts = []
        for r0 in recs(tag):
            r = decimated(r0, k)
            ds = build_dataset([r], win, 0.1, "cam", 0.15, rich=True, shape=True, history=hist > 0)
            starts = np.arange(len(ds.y1)) * max(1, int(round(0.1 * r.fs)))
            parts.append(dict(X=ds.X, y1=ds.y1, A=ds.A, D=ds.D, late=r.t[starts] - r.t[0] >= 3.0,
                              cam=np.full(len(ds.y1), r0.has_cam and r0.kind == "finger"),
                              kind=np.full(len(ds.y1), r0.kind)))
        _sets[key] = {a: np.concatenate([p[a] for p in parts]) for a in parts[0]}
    return _sets[key]


def cols(name):
    return {"band": slice(0, 64), "signed": slice(64, 88), "both": slice(0, 88), "all": slice(0, 104), "which": slice(88, None)}[name]


def make(model):
    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier

    if model == "trees":
        return ExtraTreesClassifier(n_estimators=100, min_samples_leaf=5, max_features="sqrt", random_state=0, n_jobs=1)
    return HistGradientBoostingClassifier(max_iter=80, max_depth=4, learning_rate=0.1, random_state=0)


def logistic():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), LogisticRegression(C=0.003, max_iter=3000))


def finger_probability(kind, X, y, Xt):
    """The app's "which finger" step. kind: mix (average of both) | trees | logreg."""
    ms = ([make("trees")] if kind != "logreg" else []) + ([logistic()] if kind != "trees" else [])
    return np.mean([m.fit(X, y).predict_proba(Xt) for m in ms], axis=0)


def fit_split(test_tag, win=0.5, k=1, feats="all", model="trees", pick_one=True, finger=None, hist=1.5):
    """Train on the other sessions, predict the late windows of `test_tag`. finger=None: the first design (the same
    features and model for both steps). finger="mix"/"trees"/"logreg": the current design's separate finger step."""
    h = hist if finger else 0.0
    tr = [dataset(t, win, k, h) for t in SESSIONS if t != test_tag]
    X, y1, A = (np.concatenate([d[a] for d in tr]) for a in ("X", "y1", "A"))
    te = dataset(test_tag, win, k, h)
    late = te["late"]
    c = cols(feats)
    Xt = te["X"][late][:, c]
    p1 = make(model).fit(X[:, c], y1).predict(Xt)
    fin = y1 == 1
    if finger:
        cf = cols("which")
        prob = np.stack([finger_probability(finger, X[fin][:, cf], A[fin, j], te["X"][late][:, cf])[:, 1]
                         for j in range(5)], axis=1)
    else:
        prob = np.stack([make(model).fit(X[fin][:, c], A[fin, j]).predict_proba(Xt)[:, 1] for j in range(5)], axis=1)
    act = (prob > 0.5) & (p1 == 1)[:, None]
    if pick_one:
        none = (p1 == 1) & ~act.any(axis=1)
        act[none, prob[none].argmax(axis=1)] = True
    return dict(p1=p1, act=act, y1=te["y1"][late], A=te["A"][late].astype(bool), D=te["D"][late], cam=te["cam"][late],
                kind=te["kind"][late])


def which_f1(parts):
    from sklearn.metrics import f1_score

    A, act = (np.concatenate([p[a] for p in parts]) for a in ("A", "act"))
    return [float(f1_score(A[:, j], act[:, j], zero_division=0)) for j in range(5)]


def moved_f1(parts):
    from sklearn.metrics import f1_score

    return float(f1_score(np.concatenate([p["y1"] for p in parts]) == 1, np.concatenate([p["p1"] for p in parts]) == 1))


# ----------------------------------------------------------------------------- parts
def current(test_tag):
    return fit_split(test_tag, finger="mix")


def part_results():
    """Headline numbers for the current app model."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.metrics import f1_score

    with ProcessPoolExecutor(WORKERS) as pool:
        res = dict(zip(SESSIONS, pool.map(current, SESSIONS)))
    # no-learning baselines on exactly the same windows
    det, truth = [], []
    for t in SESSIONS:
        for r in recs(t):
            L, hop = int(round(0.5 * r.fs)), max(1, int(round(0.1 * r.fs)))
            starts = np.arange(0, len(r.t) - L + 1, hop)
            on = dsp.run_detector(r)[1]
            late = r.t[starts] - r.t[0] >= 3.0
            det.append(np.array([on[s:s + L].mean() > 0.25 for s in starts])[late])
        truth.append(res[t]["y1"] == 1)
    det, truth = np.concatenate(det), np.concatenate(truth)
    per = which_f1([res[t] for t in FINGER_TEST])
    fin = [res[t] for t in FINGER_TEST]
    y1, A, act = (np.concatenate([p[a] for p in fin]) for a in ("y1", "A", "act"))
    # stage 3 (how far it curled): normalised mean squared error on camera-labelled windows where that finger moves
    nmse = []
    parts = []
    for test in FINGER_TEST:
        tr = [dataset(t) for t in SESSIONS if t != test]
        X, At, D = (np.concatenate([d[a] for d in tr]) for a in ("X", "A", "D"))
        te = dataset(test)
        keep = te["late"] & te["cam"]
        pred = np.zeros((keep.sum(), 5))
        for j in range(5):
            m = At[:, j] == 1
            pred[:, j] = HistGradientBoostingRegressor(max_iter=80, max_depth=4, learning_rate=0.1, random_state=0).fit(
                X[m][:, :88], D[m, j]).predict(te["X"][keep][:, :88])
        parts.append((pred, te["D"][keep], te["A"][keep].astype(bool)))
    pred, D, Am = (np.concatenate([p[i] for p in parts]) for i in range(3))
    for j in range(5):
        m = Am[:, j]
        nmse.append(float(np.mean((pred[m, j] - D[m, j]) ** 2) / np.var(D[m, j])))
    everything = [res[t] for t in SESSIONS]
    out = dict(moved_f1=moved_f1(everything), detector_f1=float(f1_score(truth, det)),
               always_moved_f1=float(f1_score(truth, np.ones_like(truth))),
               which_f1_mean=float(np.mean(per)), which_f1=dict(zip(FINGERS, per)),
               exact_set=float((act[y1 == 1] == A[y1 == 1]).all(axis=1).mean()),
               nmse_mean=float(np.mean(nmse)), nmse=dict(zip(FINGERS, nmse)),
               windows=int(len(truth)), takes={t: len(recs(t)) for t in SESSIONS})
    store("results", out)
    print(json.dumps(out, indent=2))


MIX = dict(finger="mix")
NL = chr(10)
WHY = [("Sample rate (first design)", [(f"416 Hz{NL}(used)", {}), ("208 Hz", dict(k=2)), ("104 Hz", dict(k=4))]),
       ("Window", [("0.25 s", dict(win=0.25, **MIX)), (f"0.5 s{NL}(used)", MIX), ("1 s", dict(win=1.0, **MIX))]),
       ("History for which finger", [(f"none{NL}(before)", {}), ("0.5 s", dict(hist=0.5, **MIX)),
                                     ("1 s", dict(hist=1.0, **MIX)), (f"1.5 s{NL}(used)", MIX),
                                     ("3 s", dict(hist=3.0, **MIX))]),
       ("Which-finger model", [(f"extra{NL}trees", dict(finger="trees")),
                               (f"logistic{NL}regression", dict(finger="logreg")), (f"average{NL}(used)", MIX)])]


def why_job(args):
    key, cfg, test = args
    return key, cfg, fit_split(test, **dict(cfg))


def part_why():
    configs = {}
    for _, items in WHY:
        for _, cfg in items:
            configs[tuple(sorted(cfg.items()))] = None
    jobs = [(key, key, t) for key in configs for t in FINGER_TEST]
    got: dict = {}
    with ProcessPoolExecutor(WORKERS) as pool:
        for i, (key, _, out) in enumerate(pool.map(why_job, jobs)):
            got.setdefault(key, []).append(out)
            print(f"why {i + 1}/{len(jobs)}", flush=True)
    table = []
    for group, items in WHY:
        for label, cfg in items:
            parts = got[tuple(sorted(cfg.items()))]
            table.append(dict(group=group, setting=label.replace("\n", " "), which_f1=float(np.mean(which_f1(parts))),
                              moved_f1=moved_f1(parts)))
    store("why", table)
    fig, axes = plt.subplots(1, 4, figsize=(15.4, 4.3), sharey=True, gridspec_kw={"width_ratios": [3, 3, 4.8, 3.4]})
    for ax, (group, items) in zip(axes, WHY):
        vals = [r["which_f1"] for r in table if r["group"] == group]
        x = np.arange(len(vals))
        ax.bar(x, vals, color=[NAVY if "used" in label else GREY for label, _ in items], width=0.68)
        for xi, v in zip(x, vals):
            ax.text(xi, v + 0.008, f"{v:.2f}", ha="center", fontsize=13, color=INK)
        ax.set_xticks(x, [label for label, _ in items], fontsize=11)
        ax.set_title(group)
        ax.set_ylim(0, 0.72)
    axes[0].set_ylabel("which finger: mean F1")
    fig.savefig(FIGS / "why.png")
    plt.close(fig)
    for r in table:
        print(r)


def part_tsne():
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler

    ds = [dataset(t, hist=1.5) for t in SESSIONS]
    X, y1, A, late, kind = (np.concatenate([d[a] for d in ds]) for a in ("X", "y1", "A", "late", "kind"))
    X, y1, A, kind = X[late], y1[late], A[late], kind[late]
    names = ["still", *FINGERS, "several fingers", "hand only"]
    lab = np.full(len(y1), -1)
    lab[y1 == 0] = 0
    one = (y1 == 1) & (A.sum(axis=1) == 1)
    lab[one] = 1 + A[one].argmax(axis=1)
    lab[(y1 == 1) & (A.sum(axis=1) > 1)] = 6
    lab[(y1 == 2) & (kind == "hand")] = 7
    rng = np.random.default_rng(0)
    pick = np.concatenate([rng.choice(np.flatnonzero(lab == c), min(330, (lab == c).sum()), replace=False)
                           for c in range(8)])
    colours = [GREY, "#2f7de1", "#f47230", "#12a886", "#f2a600", "#e0679c", "#6a4ce2", "#117a22"]
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.9))
    sil = {}
    for ax, (title, c) in zip(axes, (("Finger-or-not inputs (104)", cols("all")), ("Which-finger inputs (655)", cols("which")))):
        Z = StandardScaler().fit_transform(np.nan_to_num(X[:, c]))
        fingers = np.flatnonzero((lab >= 1) & (lab <= 5))
        sub = rng.choice(fingers, min(4000, len(fingers)), replace=False)
        sil[title] = float(silhouette_score(Z[sub], lab[sub]))
        E = TSNE(2, perplexity=35, init="pca", random_state=0).fit_transform(PCA(30, random_state=0).fit_transform(Z[pick]))
        for k in range(8):
            m = lab[pick] == k
            ax.scatter(E[m, 0], E[m, 1], s=9, color=colours[k], alpha=0.75, linewidths=0, label=names[k])
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
    axes[1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5), markerscale=2.2, fontsize=12)
    fig.savefig(FIGS / "tsne.png")
    plt.close(fig)
    store("tsne_silhouette_5_fingers", sil)
    print("silhouette (5 single-finger classes):", sil)


# ---- mounts and people: Gavin's protocol (experiments/06 E, F) with the app's current classifier and features
def one_finger_windows(subject, root, tag):
    rs = [r for r in load_all(root, [subject], [tag]) if r.rate_hz == 416]
    features.HIST_S = 1.5
    ds = build_dataset(rs, 0.5, 0.1, "cam", 0.15, rich=True, shape=True, history=True)
    m = (ds.y1 == 1) & (ds.A.sum(axis=1) == 1)
    return np.nan_to_num(ds.X[m][:, cols("which")]), ds.A[m].argmax(axis=1), ds.rec[m]


def cross(groups: dict):
    from sklearn.metrics import f1_score
    from sklearn.model_selection import GroupKFold

    keys = list(groups)
    M = np.zeros((len(keys), len(keys)))
    for i, a in enumerate(keys):
        Xa, ya, ga = groups[a]
        def predict(X, y, Xt):
            return np.unique(y)[finger_probability("mix", X, y, Xt).argmax(axis=1)]

        for j, b in enumerate(keys):
            Xb, yb, _ = groups[b]
            if a == b:
                pred = np.empty_like(ya)
                for tr, te in GroupKFold(min(5, len(np.unique(ga)))).split(Xa, ya, ga):
                    pred[te] = predict(Xa[tr], ya[tr], Xa[te])
            else:
                pred = predict(Xa, ya, Xb)
            M[i, j] = f1_score(yb, pred, average="macro", zero_division=0)
    return keys, M


def heatmap(keys, M, name, size):
    fig, ax = plt.subplots(figsize=size)
    ax.imshow(M, cmap="Blues", vmin=0, vmax=0.65)
    for i in range(len(keys)):
        for j in range(len(keys)):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=15,
                    color="white" if M[i, j] > 0.38 else INK, fontweight="bold" if i == j else "normal")
    ax.set_xticks(range(len(keys)), keys, rotation=25, ha="right")
    ax.set_yticks(range(len(keys)), keys)
    ax.set_xlabel("tested on")
    ax.set_ylabel("trained on")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.savefig(FIGS / name)
    plt.close(fig)


def part_mounts():
    shared = ROOT / "shared"
    gav = shared / "gavin" / "data"
    mounts = {"older (flipped side)": "main", "bare 1": "mount-bare-1", "bare 2": "mount-bare-2", "cloth": "mount-cloth-1",
              "flipped": "mount-flipped-1", "wrist": "place-wrist-1"}
    keys, M = cross({k: one_finger_windows("gavin", gav, t) for k, t in mounts.items()})
    heatmap(keys, M, "mounts.png", (7.4, 5.6))
    store("mounts", dict(keys=keys, matrix=M.round(3).tolist()))
    print(keys, "\n", M.round(2))
    keys, M = cross({"Gavin": one_finger_windows("gavin", gav, "main"),
                     "Mariyon": one_finger_windows("jay", shared / "jayzs" / "data", "main")})
    heatmap(keys, M, "people.png", (4.6, 3.9))
    store("people", dict(keys=keys, matrix=M.round(3).tolist()))
    print(keys, "\n", M.round(2))


def part_signals():
    """Finger spectrum (all finger takes of main, day2, day3) and hand-motion signal (hand-only takes, day4 + day5)."""
    takes = [r for t in FINGER_TEST for r in recs(t) if r.kind == "finger"]
    fs = float(np.mean([r.fs for r in takes]))
    grid = np.linspace(0.5, 0.49 * fs, 160)
    fig, axes = plt.subplots(2, 1, figsize=(7.4, 6.4))
    ex = next(r for r in recs("day3") if "middle_p50-0-50" in r.name)
    t = ex.rel
    a = ex.acc - np.median(ex.acc[ex.rest_mask], axis=0)
    keep = ex.t - ex.t[0] > 1.0
    axes[0].plot(t[keep], np.linalg.norm(a[keep], axis=1), color=NAVY, lw=0.8)
    axes[0].axvspan(0, ex.move_dur, color=GOLD, alpha=0.14, lw=0)
    axes[0].set_title("One finger moving (shaded)")
    axes[0].set_ylabel("acceleration change (g)")
    axes[0].set_xlabel("time (s)")
    cut = {}
    P = {n: {"move": [], "rest": []} for n in ("acc", "gyr")}
    for r in takes:                                  # same method as analyze.py spectra
        mv, st = r.phase == "MOVE", r.rest_mask
        if mv.sum() < 2 * r.fs or st.sum() < 1.5 * r.fs:
            continue
        nper = int(min(2 * r.fs, mv.sum() // 2, st.sum() // 2))
        for n, x in (("acc", r.acc), ("gyr", r.gyr)):
            f, pm = dsp.psd(x[mv], r.fs, nper)
            _, pr = dsp.psd(x[st], r.fs, nper)
            P[n]["move"].append(np.interp(grid, f, pm))
            P[n]["rest"].append(np.interp(grid, f, pr))
    for n in P:
        excess = np.maximum(np.array(P[n]["move"]) - np.array(P[n]["rest"]), 0).mean(axis=0)
        cut[n] = float(np.interp(0.99, np.cumsum(excess) / excess.sum(), grid))
    axes[1].semilogy(grid, np.mean(P["acc"]["move"], axis=0), color=NAVY, label="finger moving")
    axes[1].semilogy(grid, np.mean(P["acc"]["rest"], axis=0), color=GREY, label="still")
    axes[1].axvline(cut["acc"], color=GOLD, ls="--", lw=2)
    axes[1].text(cut["acc"] + 3, axes[1].get_ylim()[1] * 0.25, f"99% of added energy\nbelow {cut['acc']:.0f} Hz",
                 color="#8a6a10", fontsize=12, va="top")
    axes[1].set_title("Accelerometer spectrum, all finger takes")
    axes[1].set_xlabel("frequency (Hz)")
    axes[1].set_ylabel("power")
    axes[1].legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(FIGS / "finger_signal.png")
    plt.close(fig)
    finger = dict(acc99_hz=cut["acc"], gyr99_hz=cut["gyr"], fs=fs, takes=len(P["acc"]["move"]))
    store("finger_signal", finger)
    print(finger)

    hand = [r for t in ("day4", "day5") for r in recs(t) if r.kind == "hand"]
    spec = {"gyr": [], "acc": []}
    peak_g = peak_a = 0.0
    clipped = 0
    for r in hand:
        mv = r.phase == "MOVE"
        nper = int(round(2.56 * r.fs))
        for n, x in (("gyr", r.gyr), ("acc", r.acc)):
            f, p = signal.welch(signal.detrend(x[mv], axis=0, type="constant"), fs=r.fs, nperseg=nper, axis=0)
            spec[n].append(np.interp(np.arange(512) / 2.56, f, p.sum(axis=1)))     # one common 0-200 Hz grid
        peak_g, peak_a = max(peak_g, np.abs(r.gyr[mv]).max()), max(peak_a, np.abs(r.acc[mv]).max())
        clipped += int(np.abs(r.gyr[mv]).max() >= 0.995 * r.meta["sensor"]["gyro_dps"])
    f = np.arange(512) / 2.56
    out = dict(takes=len(hand), peak_gyro_dps=float(peak_g), peak_acc_g=float(peak_a), gyro_clipped_takes=clipped,
               fs=float(np.mean([r.fs for r in hand])))
    for n in spec:
        p = np.mean(spec[n], axis=0)
        c = np.cumsum(p[1:]) / p[1:].sum()
        out[f"{n}_dominant_hz"] = float(f[1:][np.argmax(p[1:])])
        out[f"{n}_95_hz"] = float(f[1:][np.searchsorted(c, 0.95)])
    fig, axes = plt.subplots(2, 1, figsize=(7.4, 6.2))
    ex = next(r for r in recs("day4") if r.kind == "hand" and r.spec["hand"] == "wrist-rotate")
    keep = ex.t - ex.t[0] > 1.0
    axes[0].plot(ex.rel[keep], np.linalg.norm(ex.gyr[keep], axis=1), color=NAVY, lw=0.9)
    axes[0].axvspan(0, ex.move_dur, color=GOLD, alpha=0.14, lw=0)
    axes[0].set_title("Gyroscope, wrist twist (shaded = moving)")
    axes[0].set_ylabel("rotation speed (deg/s)")
    axes[0].set_xlabel("time (s)")
    p = np.mean(spec["gyr"], axis=0)
    m = f <= 25
    axes[1].semilogy(f[m], p[m], color=NAVY)
    axes[1].fill_between(f[f <= out["gyr_95_hz"]], p[f <= out["gyr_95_hz"]], p[m].min(), color=GOLD, alpha=0.3)
    axes[1].axvline(out["gyr_95_hz"], color=GOLD, ls="--", lw=2)
    axes[1].text(out["gyr_95_hz"] + 0.6, p[m].max() * 0.5, f"95% of energy\nbelow {out['gyr_95_hz']:.1f} Hz",
                 color="#8a6a10", fontsize=12, va="top")
    axes[1].set_title(f"Gyroscope spectrum, {len(hand)} hand-only takes")
    axes[1].set_xlabel("frequency (Hz)")
    axes[1].set_ylabel("power")
    fig.tight_layout()
    fig.savefig(FIGS / "hand_signal.png")
    plt.close(fig)
    store("hand_signal", out)
    print(out)


PARTS = dict(signals=part_signals, results=part_results, why=part_why, tsne=part_tsne, mounts=part_mounts)

if __name__ == "__main__":
    FIGS.mkdir(exist_ok=True)
    for name in sys.argv[1:] or PARTS:
        print(f"===== {name}", flush=True)
        PARTS[name]()
