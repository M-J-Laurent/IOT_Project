#!/usr/bin/env python3
"""Every figure + table for the final report, straight from the recordings. Re-run it whenever new data lands.

  cd ~/Desktop/IOT_Project
  app/.venv/bin/python experiments/03_report_figures/run.py            # everything (a few minutes)
  app/.venv/bin/python experiments/03_report_figures/run.py --quick    # skip t-SNE and the why-ablations

Reads every recording in app/finger_data/, testing/fingerMotion/data/ and shared/<owner>/data/, all subjects, all tags.
Writes results.md (tables + what each one means), results.json and figs/*.png next to this file.

Parts (rubric item in brackets):
  A  finger signal FFT/PSD                                   [Lab 9 (1) FFT of the target signal]
  B  key features + t-SNE of the finger features             [Lab 9 (2)-(4)]
  C  classifiers on the finger features: SVM vs baselines    [Lab 10 + group "compare with baselines"]
  D  why 416 Hz / why a 0.5 s window / why these features    [the TA's "prove why you used it"]
  E  mounting: train on one mount (tag), test on another     [TA requirement]
  F  people: train on one subject, test on another           [group "different team members"]
  H  hand-motion type (still / wrist-flex / ...): FFT, features, t-SNE, SVM   [Lab 9 + 10 on the hand signal]

All scores are out-of-fold with folds grouped by recording: neighbouring windows of one take are near-duplicates,
so a random window split would leak and look far better than it is.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "testing" / "fingerMotion"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import signal  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.dummy import DummyClassifier  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.feature_selection import f_classif  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.manifold import TSNE  # noqa: E402
from sklearn.metrics import confusion_matrix, f1_score, silhouette_score  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.svm import SVC, LinearSVC  # noqa: E402

import dsp  # noqa: E402  testing/fingerMotion
from dataio import Recording, load_all  # noqa: E402
from features import N_BANDS, RICH_NAMES, band_edges, build_dataset, feature_names  # noqa: E402
from labels import FINGERS  # noqa: E402

OUT = Path(__file__).resolve().parent
FIGS = OUT / "figs"
DATA_DIRS = [ROOT / "app" / "finger_data", ROOT / "testing" / "fingerMotion" / "data", ROOT / "shared"]

# ---- look: validated categorical palette (fixed order), recessive axes, text in ink colours --------------------
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2", "#008a17", "#ec4647"]
STILL_C = "#b0b0b0"
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
    "lines.linewidth": 2,
})

WIN, HOP, LAG = 0.5, 0.1, 0.15  # the live app's settings
N_BAND_FEATS = 8 * N_BANDS       # build_dataset: 64 band powers first, then the 24 signed ('rich') features
MD: list[str] = []               # results.md, built up as we go
JS: dict = {}                    # results.json


def say(s: str = ""):
    print(s)
    MD.append(s)


def table(header: list[str], rows: list[list]) -> None:
    fmt = lambda v: f"{v:.3f}" if isinstance(v, (float, np.floating)) else str(v)  # noqa: E731
    say("| " + " | ".join(header) + " |")
    say("|" + "---|" * len(header))
    for r in rows:
        say("| " + " | ".join(fmt(v) for v in r) + " |")
    say()


def save(fig, name: str) -> str:
    fig.savefig(FIGS / name)
    plt.close(fig)
    say(f"![{name}](figs/{name})")
    say()
    return name


# ---- models + grouped cross-validation -------------------------------------------------------------------------
def models() -> dict:
    return {
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC(C=10, gamma="scale", class_weight="balanced")),
        "SVM (linear)": make_pipeline(StandardScaler(), LinearSVC(C=0.1, class_weight="balanced", max_iter=5000)),
        "Gradient boosting (app)": HistGradientBoostingClassifier(max_iter=80, max_depth=4, learning_rate=0.1,
                                                                   random_state=0),
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced")),
        "Majority class (floor)": DummyClassifier(strategy="most_frequent"),
    }


SVM, GBM = "SVM (RBF)", "Gradient boosting (app)"


def oof(model, X, y, groups, k: int = 5) -> np.ndarray:
    """Out-of-fold predictions, folds grouped by recording."""
    pred = np.empty_like(y)
    n = min(k, len(np.unique(groups)))
    for tr, te in GroupKFold(n_splits=n).split(X, y, groups):
        if len(np.unique(y[tr])) < 2:
            pred[te] = y[tr][0]
            continue
        pred[te] = clone(model).fit(X[tr], y[tr]).predict(X[te])
    return pred


def fit_predict(model, Xtr, ytr, Xte) -> np.ndarray:
    if len(np.unique(ytr)) < 2:
        return np.full(len(Xte), ytr[0])
    return clone(model).fit(Xtr, ytr).predict(Xte)


# ---- data ------------------------------------------------------------------------------------------------------
def load(dirs: list[Path], rate: int) -> list[Recording]:
    every, seen = [], set()
    for d in dirs:
        if d.exists():
            for r in load_all(d):  # the same take can be both in a working folder and in shared/: keep the first
                if r.name not in seen:
                    seen.add(r.name)
                    every.append(r)
    keep = [r for r in every if r.rate_hz == rate]
    say(f"Recordings: {len(keep)} at {rate} Hz (of {len(every)} found in "
        f"{', '.join(str(d.relative_to(ROOT)) for d in dirs if d.exists())}).")
    by = {}
    for r in keep:
        by.setdefault((r.subject, r.tag), 0)
        by[(r.subject, r.tag)] += 1
    table(["subject", "tag (mount / session)", "recordings"], [[s, t, n] for (s, t), n in sorted(by.items())])
    return keep


def decimated(r: Recording, k: int) -> Recording:
    """The same take as if the sensor had run k times slower (anti-alias filter, then keep every k-th sample)."""
    if k == 1:
        return r
    d = Recording.__new__(Recording)
    d.__dict__.update(r.__dict__)
    d.t, d.phase, d.nominal, d.rel = r.t[::k], r.phase[::k], r.nominal[::k], r.rel[::k]
    d.acc = signal.decimate(r.acc, k, axis=0, zero_phase=True)
    d.gyr = signal.decimate(r.gyr, k, axis=0, zero_phase=True)
    d.fs = r.fs / k
    d.cam_positions = lambda anchor=True, _r=r, _k=k: (None if (p := _r.cam_positions(anchor)) is None else p[::_k])
    return d


class Tasks:
    """The two questions the finger model answers, as plain classification problems.
    detect: did a finger move in this window? (1) vs still or hand-only motion (0)
    which : which finger moved? (only windows where exactly one finger moved) -> 0..4"""

    def __init__(self, recs: list[Recording], win=WIN, hop=HOP, k: int = 1):
        ds = build_dataset([decimated(r, k) for r in recs], win, hop, "cam", LAG, rich=True)
        self.ds = ds
        self.X = np.nan_to_num(ds.X)
        self.groups = ds.rec
        self.y_detect = (ds.y1 == 1).astype(int)
        self.m_which = (ds.y1 == 1) & (ds.A.sum(axis=1) == 1)
        self.y_which = ds.A[self.m_which].argmax(axis=1)

    def cols(self, which: str) -> slice:
        return {"band": slice(0, N_BAND_FEATS), "signed": slice(N_BAND_FEATS, None), "both": slice(None)}[which]

    def score(self, model, feats: str = "both") -> dict:
        c = self.cols(feats)
        pd_ = oof(model, self.X[:, c], self.y_detect, self.groups)
        pw = oof(model, self.X[self.m_which][:, c], self.y_which, self.groups[self.m_which])
        return dict(detect_f1=f1_score(self.y_detect, pd_, zero_division=0),
                    which_macro_f1=f1_score(self.y_which, pw, average="macro", zero_division=0),
                    which_per_finger=f1_score(self.y_which, pw, average=None, labels=range(5), zero_division=0),
                    _pred_which=pw)


def detector_baseline(recs: list[Recording], t: Tasks) -> float:
    """lab06-style energy detector (no learning): a window counts as 'finger moved' if the detector is on for
    more than a quarter of it. It reacts to any motion, so hand-only motion counts against it."""
    pred = []
    for r in recs:
        L, h = int(round(WIN * r.fs)), max(1, int(round(HOP * r.fs)))
        starts = np.arange(0, len(r.t) - L + 1, h)
        if len(starts) == 0:
            continue
        _, on = dsp.run_detector(r)
        pred.append(np.array([on[s:s + L].mean() > 0.25 for s in starts]))
    pred = np.concatenate(pred).astype(int)
    assert len(pred) == len(t.y_detect), "detector windows don't line up with the dataset windows"
    return f1_score(t.y_detect, pred, zero_division=0)


# ---- A: FFT / PSD of the finger signal ---------------------------------------------------------------------------
def part_a(recs: list[Recording]):
    say("## A. Finger signal spectrum (Lab 9: FFT of the target signal)")
    fingers_only = [r for r in recs if r.kind == "finger"]
    if not fingers_only:
        say("_No finger-only recordings._\n")
        return
    fs = float(np.median([r.fs for r in fingers_only]))
    nper = 256
    out = {}
    for name, attr in (("accelerometer", "acc"), ("gyroscope", "gyr")):
        mv, rs = [], []
        for r in fingers_only:
            x = getattr(r, attr)
            x = x - np.median(x[r.rest_mask], axis=0)
            for mask, acc in ((r.phase == "MOVE", mv), (r.rest_mask, rs)):
                if mask.sum() > nper:
                    f, p = dsp.psd(x[mask], r.fs, nper)
                    acc.append(np.interp(np.fft.rfftfreq(nper, 1 / fs), f, p))
        f = np.fft.rfftfreq(nper, 1 / fs)
        out[name] = (f, np.mean(mv, axis=0), np.mean(rs, axis=0))

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharex=True)
    rows = []
    for ax, (name, (f, pm, pr)) in zip(axes, out.items()):
        ax.semilogy(f, pr, color=STILL_C, label="still")
        ax.semilogy(f, pm, color=SERIES[0], label="finger moving")
        for cut, lab, yf in ((52, "limit if sampled\nat 104 Hz", 0.97), (104, "limit if sampled\nat 208 Hz", 0.80)):
            ax.axvline(cut, color=INK2, lw=0.8, ls="--")
            ax.text(cut + 3, yf, lab, color=INK2, fontsize=7, va="top", transform=ax.get_xaxis_transform())
        ax.set_title(name)
        ax.set_xlabel("frequency (Hz)")
        ax.set_xlim(0, f[-1])
        excess = np.clip(pm - pr, 0, None)
        tot = excess[f > 1].sum()
        rows.append([name, f"{f[np.argmax(excess * (f > 1))]:.1f} Hz",
                     *(excess[(f > cut)].sum() / tot for cut in (26, 52, 104)), float(np.median(pm / np.maximum(pr, 1e-30)))])
    axes[0].set_ylabel("power")
    axes[0].legend(loc="lower left")
    fig.suptitle(f"Finger movement vs still: average spectrum over {len(fingers_only)} takes "
                 f"(sensor set to 416 Hz, measured {fs:.0f} Hz)",
                 x=0.01, ha="left", fontsize=10, color=INK)
    save(fig, "A_finger_psd.png")
    say("Extra energy while a finger moves (moving minus still) and how much of it lies above each cut-off. "
        "Energy above a cut-off is lost if the sensor runs at twice that cut-off.")
    table(["sensor", "peak of the extra energy", "share above 26 Hz (lost at 52 Hz)", "share above 52 Hz (lost at 104 Hz)",
           "share above 104 Hz (lost at 208 Hz)", "median move/still power ratio"], rows)
    JS["A"] = {r[0]: dict(peak=r[1], above26=r[2], above52=r[3], above104=r[4]) for r in rows}


# ---- B: key features + t-SNE -------------------------------------------------------------------------------------
ALL_NAMES = feature_names() + RICH_NAMES


def tsne_labels(t: Tasks) -> tuple[np.ndarray, list[str], list[str]]:
    ds = t.ds
    lab = np.full(len(ds.y1), 0)                       # 0 still
    lab[ds.y1 == 2] = 7                                # hand motion only
    single = (ds.y1 == 1) & (ds.A.sum(axis=1) == 1)
    lab[single] = 1 + ds.A[single].argmax(axis=1)      # 1..5 one finger
    lab[(ds.y1 == 1) & (ds.A.sum(axis=1) > 1)] = 6     # several fingers
    names = ["still", *FINGERS, "several fingers", "hand motion only"]
    colors = [STILL_C, *SERIES[:5], SERIES[5], SERIES[6]]
    return lab, names, colors


def part_b(t: Tasks, quick: bool):
    say("## B. Key features and t-SNE (Lab 9: key features, feature extraction, visualise + effectiveness)")
    say(f"Feature extraction: {WIN} s windows every {HOP} s. Per window: log band power in {N_BANDS} log-spaced bands "
        f"(2 Hz to 0.45 x sample rate) for each accel/gyro axis and the accel/gyro sums (64), plus 24 signed features "
        f"(mean, net change, std per axis, axis-pair correlations) after removing the take's own still baseline. "
        f"Every feature is normalised by the median of that take's still windows (a per-wear calibration).")
    say()
    F, _ = f_classif(t.X[t.m_which], t.y_which)
    F = np.nan_to_num(F)
    top = np.argsort(F)[::-1][:12]
    table(["rank", "feature", "ANOVA F (which finger)"], [[i + 1, ALL_NAMES[j], float(F[j])] for i, j in enumerate(top)])
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.barh(range(len(top))[::-1], F[top], color=SERIES[0], height=0.7)
    ax.set_yticks(range(len(top))[::-1], [ALL_NAMES[j] for j in top])
    ax.set_xlabel("ANOVA F-score for telling the 5 fingers apart (higher = more useful)")
    ax.set_title("Most useful features for 'which finger'")
    ax.grid(axis="y", visible=False)
    save(fig, "B_top_features.png")
    JS["B_top_features"] = [[ALL_NAMES[j], float(F[j])] for j in top]

    rows = []
    for fs_name in ("band", "signed", "both"):
        Xs = StandardScaler().fit_transform(t.X[t.m_which][:, t.cols(fs_name)])
        s = silhouette_score(Xs, t.y_which, sample_size=min(2000, len(Xs)), random_state=0)
        rows.append([fs_name, float(s)])
    say("Silhouette of the 5 finger classes in feature space (-1..1, higher = fingers form tighter, separate groups):")
    table(["feature set", "silhouette"], rows)
    JS["B_silhouette"] = dict(rows)

    if quick:
        return
    lab, names, colors = tsne_labels(t)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(lab), size=min(2500, len(lab)), replace=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    for ax, (fs_name, title) in zip(axes, (("band", "band power only (64)"), ("both", "band power + signed (88)"))):
        Z = TSNE(perplexity=30, init="pca", random_state=0).fit_transform(
            StandardScaler().fit_transform(t.X[idx][:, t.cols(fs_name)]))
        for c in range(len(names)):
            m = lab[idx] == c
            if m.any():
                ax.scatter(Z[m, 0], Z[m, 1], s=5, color=colors[c], alpha=0.75, linewidths=0, label=names[c])
        ax.set_title(f"t-SNE: {title}")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    axes[1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5), markerscale=3)
    save(fig, "B_tsne_fingers.png")


# ---- C: classifiers ----------------------------------------------------------------------------------------------
def part_c(recs: list[Recording], t: Tasks) -> dict:
    say("## C. Classifiers on these features (Lab 10: SVM + validation; group: compare with baselines)")
    say(f"Windows: {len(t.y_detect)} total, {t.y_detect.sum()} with a finger moving, {t.m_which.sum()} with exactly one "
        f"finger moving. Folds grouped by recording ({len(np.unique(t.groups))} recordings).")
    say()
    res, rows = {}, []
    det = detector_baseline(recs, t)
    rows.append(["Energy detector, no learning (lab06)", det, "n/a"])
    for name, m in models().items():
        t0 = time.time()
        res[name] = t.score(m)
        rows.append([name, res[name]["detect_f1"], res[name]["which_macro_f1"]])
        print(f"  {name}: {time.time() - t0:.1f}s")
    table(["method", "F1: did a finger move?", "macro F1: which finger?"], rows)
    say("Per finger (F1, 'which finger' task):")
    table(["method", *FINGERS], [[n, *res[n]["which_per_finger"]] for n in (SVM, GBM)])
    JS["C"] = {"detector_detect_f1": det,
               **{n: dict(detect_f1=v["detect_f1"], which_macro_f1=v["which_macro_f1"],
                          which_per_finger=dict(zip(FINGERS, map(float, v["which_per_finger"])))) for n, v in res.items()}}

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
    names = ["Energy detector, no learning (lab06)", *res]
    vals = [[det, *(res[n]["detect_f1"] for n in res)], [np.nan, *(res[n]["which_macro_f1"] for n in res)]]
    for ax, v, title in zip(axes, vals, ("Did a finger move? (F1)", "Which finger? (macro F1, 5 classes)")):
        y = np.arange(len(names))[::-1]
        ax.barh(y, np.nan_to_num(v), color=[SERIES[0] if n == SVM else "#84b9f3" for n in names], height=0.65)
        for yi, vi in zip(y, v):
            ax.text((0 if np.isnan(vi) else vi) + 0.01, yi, "n/a" if np.isnan(vi) else f"{vi:.2f}", va="center",
                    fontsize=8, color=INK)
        ax.set_xlim(0, 1)
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(np.arange(len(names))[::-1], names)
    save(fig, "C_classifiers.png")

    cm = confusion_matrix(t.y_which, res[SVM]["_pred_which"], labels=range(5), normalize="true")
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=8, color="white" if cm[i, j] > 0.55 else INK)
    ax.set_xticks(range(5), FINGERS, rotation=30)
    ax.set_yticks(range(5), FINGERS)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("SVM: which finger (row-normalised)")
    ax.grid(False)
    save(fig, "C_svm_confusion.png")
    return res


# ---- D: why 416 Hz / 0.5 s / these features ----------------------------------------------------------------------
def part_d(recs: list[Recording], base: Tasks):
    say("## D. Why these settings (one change at a time, everything else at the app's settings)")
    configs = [("sample rate", "416 Hz (used)", dict(k=1)), ("sample rate", "208 Hz", dict(k=2)),
               ("sample rate", "104 Hz", dict(k=4)),
               ("window", "0.25 s", dict(win=0.25)), ("window", "0.5 s (used)", dict(win=0.5)),
               ("window", "1.0 s", dict(win=1.0)),
               ("features", "band power only", dict(feats="band")), ("features", "signed only", dict(feats="signed")),
               ("features", "both (used)", dict(feats="both"))]
    ms = {SVM: models()[SVM], GBM: models()[GBM]}
    rows, js = [], []
    for group, label, cfg in configs:
        t0 = time.time()
        k, win, feats = cfg.get("k", 1), cfg.get("win", WIN), cfg.get("feats", "both")
        t = base if (k == 1 and win == WIN) else Tasks(recs, win=win, k=k)
        sc = {n: t.score(m, feats) for n, m in ms.items()}
        rows.append([group, label, sc[SVM]["detect_f1"], sc[SVM]["which_macro_f1"], sc[GBM]["detect_f1"],
                     sc[GBM]["which_macro_f1"]])
        js.append(dict(group=group, setting=label, **{f"{n}|{m}": float(sc[n][m]) for n in ms
                                                      for m in ("detect_f1", "which_macro_f1")}))
        print(f"  {group} {label}: {time.time() - t0:.1f}s")
    table(["choice", "setting", "SVM: finger moved F1", "SVM: which finger F1", "GB: finger moved F1",
           "GB: which finger F1"], rows)
    JS["D"] = js

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), sharey=True)
    for ax, group in zip(axes, ("sample rate", "window", "features")):
        sub = [r for r in rows if r[0] == group]
        x = np.arange(len(sub))
        for off, (col, name, c) in zip((-0.18, 0.18), ((3, "SVM (RBF)", SERIES[0]), (5, "Gradient boosting", SERIES[1]))):
            ax.bar(x + off, [r[col] for r in sub], width=0.34, color=c, label=name)
            for xi, r in zip(x, sub):
                ax.text(xi + off, r[col] + 0.01, f"{r[col]:.2f}", ha="center", fontsize=7, color=INK)
        ax.set_xticks(x, [r[1] for r in sub], fontsize=8)
        ax.set_title(group)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("macro F1: which finger")
    axes[0].set_ylim(0, 1)
    axes[2].legend(loc="upper right")
    save(fig, "D_why_settings.png")


# ---- E / F: train on one group (mount or person), test on another -----------------------------------------------
def cross_matrix(t: Tasks, key: np.ndarray, title: str, fname: str, js_key: str):
    keys = sorted(set(key[t.m_which]))
    ms = {SVM: models()[SVM], GBM: models()[GBM]}
    mats = {n: np.full((len(keys), len(keys)), np.nan) for n in ms}
    kw = key[t.m_which]
    Xw = t.X[t.m_which]
    for i, a in enumerate(keys):
        for j, b in enumerate(keys):
            for n, m in ms.items():
                if a == b:  # within the same group: grouped CV
                    sel = kw == a
                    if len(np.unique(t.groups[t.m_which][sel])) < 2:
                        continue
                    p = oof(m, Xw[sel], t.y_which[sel], t.groups[t.m_which][sel])
                    mats[n][i, j] = f1_score(t.y_which[sel], p, average="macro", zero_division=0)
                else:
                    tr, te = kw == a, kw == b
                    if tr.sum() and te.sum():
                        p = fit_predict(m, Xw[tr], t.y_which[tr], Xw[te])
                        mats[n][i, j] = f1_score(t.y_which[te], p, average="macro", zero_division=0)
    for n in ms:
        say(f"**{n}**, macro F1 'which finger' (rows = trained on, columns = tested on; diagonal = cross-validated "
            f"within that group):")
        table(["trained on \\ tested on", *keys], [[a, *mats[n][i]] for i, a in enumerate(keys)])
    JS[js_key] = {n: dict(keys=keys, matrix=np.where(np.isnan(v), None, v).tolist()) for n, v in mats.items()}

    fig, axes = plt.subplots(1, 2, figsize=(4.0 * 2 + 0.8 * len(keys), 3.2 + 0.25 * len(keys)), sharey=True)
    fig.subplots_adjust(wspace=0.08)
    for k, (ax, (n, M)) in enumerate(zip(axes, mats.items())):
        ax.imshow(np.nan_to_num(M, nan=0), cmap="Blues", vmin=0, vmax=1)
        for i in range(len(keys)):
            for j in range(len(keys)):
                v = M[i, j]
                ax.text(j, i, "-" if np.isnan(v) else f"{v:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if (not np.isnan(v) and v > 0.55) else INK)
        ax.set_xticks(range(len(keys)), keys, rotation=30, ha="right")
        ax.set_yticks(range(len(keys)), keys)
        ax.set_xlabel("tested on")
        if k == 0:
            ax.set_ylabel("trained on")
        ax.set_title(n)
        ax.grid(False)
    fig.suptitle(title, x=0.01, ha="left", fontsize=10, color=INK)
    save(fig, fname)


def part_e(t: Tasks):
    say("## E. Mounting (train on one mount, test on another)")
    for subj in sorted(set(t.ds.subject)):
        tags = sorted(x for x in set(t.ds.tag[t.ds.subject == subj]) if not x.startswith("hand"))
        if len(tags) < 2:
            say(f"_{subj}: only one mount recorded ({tags[0]}). Record more with "
                f"`python finger_record.py session single --subject {subj} --speeds med --reps 5 --tag <mount>`._\n")
            continue
        sel = t.ds.subject == subj
        sub = Tasks.__new__(Tasks)
        sub.ds, sub.X, sub.groups, sub.y_detect = t.ds, t.X, t.groups, t.y_detect
        sub.m_which = t.m_which & sel & ~np.char.startswith(t.ds.tag.astype(str), "hand")
        sub.y_which = t.ds.A[sub.m_which].argmax(axis=1)
        cross_matrix(sub, t.ds.tag, f"{subj}: which finger, across mounts", f"E_mounts_{subj}.png", f"E_{subj}")


def part_f(t: Tasks):
    say("## F. People (train on one team member, test on the other)")
    if len(set(t.ds.subject)) < 2:
        say(f"_Only one subject so far ({t.ds.subject[0]}). Re-run after the teammate's recordings are in._\n")
        return
    cross_matrix(t, t.ds.subject, "Which finger, across people", "F_people.png", "F")


# ---- H: hand-motion type (Lab 9 + 10 on the hand signal) ---------------------------------------------------------
HAND_CLASSES = ["still", "wrist-flex", "wrist-rotate", "arm-swing", "translate", "walk"]
HAND_WIN, HAND_HOP = 2.0, 0.5
HAND_BANDS = np.array([0.3, 1.0, 2.0, 4.0, 8.0, 16.0])  # hand motion lives below ~4 Hz (95% of gyro energy < 3.5 Hz)
CH8 = ["aX", "aY", "aZ", "gX", "gY", "gZ", "|a|", "|g|"]


def hand_feature_names() -> list[str]:
    return ([f"{c}_{s}" for c in CH8 for s in ("mean", "std", "range")] +
            [f"{c}_{lo:g}-{hi:g}Hz" for c in CH8 for lo, hi in zip(HAND_BANDS[:-1], HAND_BANDS[1:])] + ["|g|_peak_freq"])


def hand_features(seg: np.ndarray, fs: float) -> np.ndarray:
    a, g = seg[:, :3], seg[:, 3:]
    x = np.hstack([seg, np.linalg.norm(a, axis=1, keepdims=True), np.linalg.norm(g, axis=1, keepdims=True)])
    time_f = np.hstack([x.mean(0), x.std(0), x.max(0) - x.min(0)])
    L = len(x)
    P = np.abs(np.fft.rfft((x - x.mean(0)) * np.hanning(L)[:, None], axis=0)) ** 2 / L
    f = np.fft.rfftfreq(L, 1 / fs)
    bands = np.stack([P[(f >= lo) & (f < hi)].sum(0) for lo, hi in zip(HAND_BANDS[:-1], HAND_BANDS[1:])])
    freq_f = np.log10(bands.T.ravel() + 1e-9)
    m = f > 0.3
    peak = f[m][np.argmax(P[m, 7])]
    return np.hstack([time_f, freq_f, peak])


def hand_dataset(recs: list[Recording]):
    X, y, g = [], [], []
    for k, r in enumerate(recs):
        hand = r.spec.get("hand", "none")
        if hand not in ("none", "still", *HAND_CLASSES):
            continue
        L, h = int(round(HAND_WIN * r.fs)), int(round(HAND_HOP * r.fs))
        sig = np.hstack([r.acc, r.gyr])
        for s in range(0, len(sig) - L + 1, h):
            moving = (r.phase[s:s + L] == "MOVE").mean() > 0.5
            lab = hand if (hand not in ("none", "still") and moving) else "still"
            if hand not in ("none", "still") and not moving and (r.phase[s:s + L] == "MOVE").any():
                continue  # half in, half out of the movement: ambiguous, skip
            X.append(hand_features(sig[s:s + L], r.fs))
            y.append(HAND_CLASSES.index(lab))
            g.append(k)
    X = np.nan_to_num(np.array(X))
    return X, np.array(y), np.array(g)


def finger_style_features(recs: list[Recording], y_len: int) -> np.ndarray:
    """The finger model's 2 Hz+ band-power features on the same 2 s hand windows (to show they miss hand motion)."""
    from features import window_features
    out = []
    for r in recs:
        hand = r.spec.get("hand", "none")
        if hand not in ("none", "still", *HAND_CLASSES):
            continue
        L, h = int(round(HAND_WIN * r.fs)), int(round(HAND_HOP * r.fs))
        sig = np.hstack([r.acc, r.gyr])
        edges = band_edges(r.fs)
        for s in range(0, len(sig) - L + 1, h):
            moving = (r.phase[s:s + L] == "MOVE").mean() > 0.5
            if hand not in ("none", "still") and not moving and (r.phase[s:s + L] == "MOVE").any():
                continue
            out.append(window_features(sig[s:s + L], r.fs, edges))
    out = np.nan_to_num(np.array(out))
    assert len(out) == y_len
    return out


def part_h(all_recs: list[Recording], quick: bool, subject: str, tags: list[str]):
    say("## H. Hand-motion type (Lab 9 + 10 on the hand signal)")
    recs = [r for r in all_recs if r.subject == subject and r.tag in tags]
    say(f"Main result: {subject}, session(s) {', '.join(tags)} ({len(recs)} recordings, one person, one mount). "
        f"Pooled data is compared at the end.")
    say()
    X, y, g = hand_dataset(recs)
    present = sorted(set(y))
    if len(present) < 3:
        say("_Not enough hand-motion recordings._\n")
        return
    counts = np.bincount(y, minlength=len(HAND_CLASSES))
    say(f"{HAND_WIN} s windows every {HAND_HOP} s. Windows per class: " +
        ", ".join(f"{c} {n}" for c, n in zip(HAND_CLASSES, counts)) + ".")
    say("Feature design from the spectrum: hand motion is slow (dominant ~0.8 Hz, 95% of gyro energy under 3.5 Hz), so "
        "the window is 2 s (0.5 Hz resolution) and the bands are 0.3-1-2-4-8-16 Hz, plus time-domain mean/std/range "
        "per axis and of |a|, |g| (the mean of the accelerometer = which way the hand points relative to gravity).")
    say()

    # spectrum per class (|g|)
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    for c in present:
        segs = []
        for r in recs:
            hand = r.spec.get("hand", "none")
            if (HAND_CLASSES[c] == "still" and hand in ("none", "still") and r.kind == "hand") or hand == HAND_CLASSES[c]:
                m = r.phase == "MOVE" if hand not in ("none", "still") else r.rest_mask | (r.phase == "MOVE")
                gm = np.linalg.norm(r.gyr[m], axis=1)
                if len(gm) > 1024:
                    f, p = signal.welch(gm - gm.mean(), r.fs, nperseg=int(4 * r.fs) if len(gm) > 4 * r.fs else 1024)
                    segs.append(np.interp(np.linspace(0, 20, 400), f, p))
        if segs:
            ax.semilogy(np.linspace(0, 20, 400), np.mean(segs, 0),
                        color=STILL_C if c == 0 else SERIES[(c - 1) % len(SERIES)], label=HAND_CLASSES[c])
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("power of |gyro|")
    ax.set_title("Hand motion spectrum by motion type")
    ax.legend(ncol=2)
    save(fig, "H_hand_psd.png")

    names = hand_feature_names()
    F, _ = f_classif(X, y)
    top = np.argsort(np.nan_to_num(F))[::-1][:10]
    table(["rank", "feature", "ANOVA F"], [[i + 1, names[j], float(F[j])] for i, j in enumerate(top)])

    Xfinger = finger_style_features(recs, len(y))
    inv = [i for i, n in enumerate(names) if n.startswith(("|a|", "|g|"))]
    sets = {"time-domain only": X[:, :24], "frequency only (0.3-16 Hz)": X[:, 24:],
            "orientation-free (|a|, |g| only)": X[:, inv], "both (designed)": X,
            "finger features (2 Hz+) instead": Xfinger}
    rows, res = [], {}
    for name, m in models().items():
        row = [name]
        for sname, Xs in sets.items():
            if sname != "both (designed)" and name not in (SVM,):
                row.append("")
                continue
            p = oof(m, Xs, y, g)
            row.append(f1_score(y, p, average="macro", labels=present, zero_division=0))
            if sname == "both (designed)":
                res[name] = p
        rows.append(row)
    say("Macro F1 over the motion types, folds grouped by recording (feature-set comparison with the SVM):")
    table(["method", *sets], rows)
    JS["H"] = {r[0]: dict(zip(sets, [None if v == "" else float(v) for v in r[1:]])) for r in rows}

    cm = confusion_matrix(y, res[SVM], labels=present, normalize="true")
    fig, ax = plt.subplots(figsize=(4.8, 4.0))
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(present)):
        for j in range(len(present)):
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=8, color="white" if cm[i, j] > 0.55 else INK)
    lbl = [HAND_CLASSES[c] for c in present]
    ax.set_xticks(range(len(present)), lbl, rotation=30)
    ax.set_yticks(range(len(present)), lbl)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("SVM: hand-motion type (row-normalised)")
    ax.grid(False)
    save(fig, "H_svm_confusion.png")

    if not quick:
        Z = TSNE(perplexity=30, init="pca", random_state=0).fit_transform(StandardScaler().fit_transform(X))
        fig, ax = plt.subplots(figsize=(6, 4.4))
        for c in present:
            m = y == c
            ax.scatter(Z[m, 0], Z[m, 1], s=7, alpha=0.8, linewidths=0, label=HAND_CLASSES[c],
                       color=STILL_C if c == 0 else SERIES[(c - 1) % len(SERIES)])
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        ax.set_title("t-SNE of the hand-motion features")
        ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), markerscale=2)
        save(fig, "H_hand_tsne.png")

    say("Does one model work across people and mounts? (SVM, designed features, folds grouped by recording)")
    others = sorted({r.subject for r in all_recs} - {subject})
    cases = [(f"{subject}, {', '.join(tags)} (main result)", recs),
             (f"{subject}, all sessions/mounts pooled", [r for r in all_recs if r.subject == subject]),
             *[(f"{o} only", [r for r in all_recs if r.subject == o]) for o in others],
             ("everyone pooled", all_recs)]
    rows = []
    for label, rs in cases:
        Xa, ya, ga = hand_dataset(rs)
        if len(set(ya)) < 3:
            continue
        pa = oof(models()[SVM], Xa, ya, ga)
        rows.append([label, len(ya), f1_score(ya, pa, average="macro", labels=sorted(set(ya)), zero_division=0)])
    table(["data", "windows", "macro F1"], rows)
    JS["H_generalisation"] = {r[0]: float(r[2]) for r in rows}


# ---- main --------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="*", type=Path, default=DATA_DIRS, help="recording folders (<subject>/<tag>/*.csv)")
    ap.add_argument("--rate", type=int, default=416, help="only recordings made at this sensor rate")
    ap.add_argument("--quick", action="store_true", help="skip t-SNE and the why-ablations")
    ap.add_argument("--parts", default="ABCDEFH", help="which parts to run, e.g. --parts CE")
    ap.add_argument("--core-tags", default="main", help="normal-mount sessions used for parts A-D and F")
    ap.add_argument("--hand-subject", default="gavin", help="part H: whose hand-motion data is the main result")
    ap.add_argument("--hand-tags", default="hand-1", help="part H: which session(s), comma list (one mount)")
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    FIGS.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    say("# GloveSense: report results")
    say(f"_generated {time.strftime('%Y-%m-%d %H:%M')} by experiments/03_report_figures/run.py_")
    say()
    recs = load([Path(d).resolve() for d in a.data], a.rate)
    if not recs:
        raise SystemExit("No recordings found.")
    core_tags = a.core_tags.split(",")
    core = [r for r in recs if r.tag in core_tags]
    say(f"Parts A-D and F use the normal-mount sessions only ({', '.join(core_tags)}: {len(core)} recordings), "
        f"because part E shows that models do not carry over between mounts. Part E uses every mount session.")
    say()
    t = Tasks(core) if set(a.parts) & set("BCDF") else None
    if "A" in a.parts:
        part_a(core)
    if "B" in a.parts:
        part_b(t, a.quick)
    if "C" in a.parts:
        part_c(core, t)
    if "D" in a.parts and not a.quick:
        part_d(core, t)
    if "E" in a.parts:
        multi = {r.subject for r in recs if not r.tag.startswith("hand")}
        multi = {sj for sj in multi if len({r.tag for r in recs if r.subject == sj and not r.tag.startswith("hand")}) > 1}
        part_e(Tasks([r for r in recs if not r.tag.startswith("hand") and r.subject in multi]) if multi else t)
    if "F" in a.parts:
        part_f(t)
    if "H" in a.parts:
        part_h(recs, a.quick, a.hand_subject, a.hand_tags.split(","))

    say(f"_took {time.time() - t_start:.0f} s_")
    full = a.parts == "ABCDEFH" and not a.quick  # partial runs must not overwrite the full results
    stem = "results" if full else "results_partial"
    (OUT / f"{stem}.md").write_text("\n".join(MD) + "\n")
    (OUT / f"{stem}.json").write_text(json.dumps(JS, indent=1, default=float))
    print(f"\nwrote {OUT / (stem + '.md')} and {len(list(FIGS.glob('*.png')))} figures in {FIGS}")


if __name__ == "__main__":
    main()
