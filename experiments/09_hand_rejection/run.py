#!/usr/bin/env python
"""Experiment 09: can slower motion features stop "finger" firing when only the hand moves?

Hand motion lives below ~4 Hz (experiment 06, Gavin); the finger features start at 2 Hz and look at 0.5 s. Each method
gives every window a "a finger is moving" score. Raising any method's threshold lowers false detections AND real ones,
so methods are compared AT THE SAME false rate on hand-only movement: how many real finger windows survive?
The control to beat is simply asking the current model to be more sure.

Primary: jay, train on one session, test on the other (main <-> day2), takes rated usable.
Sensitivity: the same including rejected hand takes (mostly rest period not still).
Second person: gavin, leave one hand-1 take out (all his hand takes are needed; the mount is then NOT unseen).

Run with the fingerMotion venv:  python experiments/09_hand_rejection/run.py
"""
from __future__ import annotations

import os
import sys
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "testing" / "fingerMotion"))

import quality  # noqa: E402
from dataio import DATA, load_all  # noqa: E402
from features import build_dataset  # noqa: E402

warnings.filterwarnings("ignore")
SLOW_S = 2.0
BANDS = np.array([0.3, 1.0, 2.0, 4.0, 8.0, 16.0])
METHODS = {
    "A": "current model, higher confidence required (control)",
    "B": "slow features added to the first stage",
    "C": "veto: current score x (1 - 'only the hand is moving', from slow features)",
    "D": "second opinion: current score x 'finger, not just hand' (fast + slow features, trained on moving windows)",
    "E": "slow features only as the first stage",
}
GROUPS = ("finger", "finger+hand", "hand", "gesture", "still")


def slow_features(seg: np.ndarray, fs: float) -> np.ndarray:
    """Gavin's hand-motion features (experiments/06_report_figures): per channel plus |a| and |g|: mean, std, range,
    log power in 0.3-1-2-4-8-16 Hz, and the strongest rotation frequency."""
    x = np.hstack([seg, np.linalg.norm(seg[:, :3], axis=1, keepdims=True), np.linalg.norm(seg[:, 3:], axis=1, keepdims=True)])
    P = np.abs(np.fft.rfft((x - x.mean(0)) * np.hanning(len(x))[:, None], axis=0)) ** 2 / len(x)
    f = np.fft.rfftfreq(len(x), 1 / fs)
    bands = np.stack([P[(f >= lo) & (f < hi)].sum(0) for lo, hi in zip(BANDS[:-1], BANDS[1:])])
    m = f > 0.3
    return np.hstack([x.mean(0), x.std(0), x.max(0) - x.min(0), np.log10(bands.T.ravel() + 1e-9), f[m][np.argmax(P[m, 7])]])


def take_data(r):
    ds = build_dataset([r], 0.5, 0.1, "cam", 0.15, rich=True, shape=True)
    L, hop = int(round(0.5 * r.fs)), max(1, int(round(0.1 * r.fs)))
    starts = np.arange(0, len(r.t) - L + 1, hop)
    sig = np.hstack([r.acc, r.gyr])
    long = int(round(SLOW_S * r.fs))
    # causal: the 2 s ENDING where the 0.5 s window ends, as the live app could compute it
    S = np.nan_to_num(np.array([slow_features(sig[max(0, s + L - long):s + L], r.fs) for s in starts]))
    still = np.array([r.rest_mask[s:s + L].all() for s in starts])
    if still.sum() >= 3:
        S = S - np.median(S[still], axis=0)
    group = np.where(ds.y1 == 0, "still", {"finger": "finger", "finger+hand": "finger+hand", "hand": "hand",
                                           "gesture": "gesture", "rest": "still"}[r.kind])
    return dict(F=ds.X, S=S, y1=ds.y1, group=group, late=r.t[starts] - r.t[0] >= 3.0, name=r.name, kind=r.kind)


def forest():
    from sklearn.ensemble import ExtraTreesClassifier

    return ExtraTreesClassifier(n_estimators=100, min_samples_leaf=5, max_features="sqrt", random_state=0, n_jobs=1)


def scores(train, test):
    """{method: score per test window (late windows only)} + the current model's own yes/no decision."""
    cat = lambda takes, k: np.concatenate([t[k] for t in takes])
    F, S, y1, g = (cat(train, k) for k in ("F", "S", "y1", "group"))
    late = cat(test, "late")
    Ft, St = cat(test, "F")[late], cat(test, "S")[late]

    def p_class(clf, X, c):
        return clf.predict_proba(X)[:, list(clf.classes_).index(c)] if c in clf.classes_ else np.zeros(len(X))

    base = forest().fit(F, y1)
    out = {"A": p_class(base, Ft, 1)}
    decision = base.predict(Ft) == 1
    out["B"] = p_class(forest().fit(np.hstack([F, S]), y1), np.hstack([Ft, St]), 1)
    keep = g != "gesture"                                  # gestures contain finger movement: don't teach either way
    only_hand = forest().fit(S[keep], (g[keep] == "hand").astype(int))
    out["C"] = out["A"] * (1 - p_class(only_hand, St, 1))
    moving = np.isin(g, ("finger", "finger+hand", "hand"))
    both = np.hstack([F, S])
    second = forest().fit(both[moving], (g[moving] != "hand").astype(int))
    out["D"] = out["A"] * p_class(second, np.hstack([Ft, St]), 1)
    out["E"] = p_class(forest().fit(S, y1), St, 1)
    return out, decision, cat(test, "group")[late]


def metrics(score, decision, group):
    from sklearn.metrics import roc_auc_score

    m = {}
    hand = score[group == "hand"]
    now = float(decision[group == "hand"].mean())          # the current model's false rate on hand-only movement
    for label, rate in (("as_now", now), ("20", 0.20), ("10", 0.10)):
        thr = np.quantile(hand, 1 - rate)
        for k in GROUPS:
            if (group == k).any():
                m[f"{label}:{k}"] = float((score[group == k] > thr).mean())
    for k in ("finger", "finger+hand"):
        if not (group == k).any():
            continue
        sel = np.isin(group, (k, "hand"))
        m[f"auc:{k}"] = float(roc_auc_score(group[sel] == k, score[sel]))
    m["now_rate"] = now
    for k in GROUPS:
        if (group == k).any():
            m[f"decision:{k}"] = float(decision[group == k].mean())
    return m


def mean_of(rows):
    return {k: float(np.mean([r[k] for r in rows if k in r])) for k in set().union(*rows)}


def table(rows_by_method):
    L = ["| method | AUC finger vs hand-only (hand still) | **AUC finger-while-hand-moves vs hand-only** | "
         "kept at 20% hand-only false: finger / finger+hand | kept at 10% hand-only false: finger / finger+hand | "
         "still flagged (at 20%) |", "|---|---|---|---|---|---|"]
    def pct(m, key):
        return f"{m[key]:.0%}" if key in m else "-"

    for k, name in METHODS.items():
        m = rows_by_method[k]
        auc = lambda g: "-" if np.isnan(m.get(f"auc:{g}", np.nan)) else f"{m[f'auc:{g}']:.2f}"
        L.append(f"| {k}. {name} | {auc('finger')} | **{auc('finger+hand')}** | {pct(m, '20:finger')} / "
                 f"{pct(m, '20:finger+hand')} | {pct(m, '10:finger')} / {pct(m, '10:finger+hand')} | {pct(m, '20:still')} |")
    return L


def describe(takes):
    w = Counter()
    for t in takes:
        for g in t["group"][t["late"]]:
            w[g] += 1
    k = Counter(t["kind"] for t in takes)
    return (f"takes: " + ", ".join(f"{a} {b}" for a, b in sorted(k.items())) + "; test windows: "
            + ", ".join(f"{a} {w[a]}" for a in GROUPS if w[a]))


def run_split(args):
    train, test = args
    out, decision, group = scores(train, test)
    return out, decision, group


def main():
    def sess(subject, root, tag, only_usable):
        recs = load_all(root, [subject], [tag])
        if only_usable:
            recs = quality.usable(recs)[0]
        return [take_data(r) for r in recs]

    L = ["# 09: rejecting hand movement with slower motion features", "",
         f"Slow features: the {SLOW_S:g} s ending with each 0.5 s window. Windows from 3 s into each test take. "
         "'Hand-only' = windows during the movement in takes where only the hand moved. Regenerate: "
         "`python experiments/09_hand_rejection/run.py`.", "",
         "**How to read it:** raising a threshold trades real detections for fewer false ones, so each method is set to "
         "the same hand-only false rate, and what counts is how many real finger windows it keeps. A is the control. "
         "AUC: 0.5 = coin flip, 1.0 = perfect. (Thresholds are set on the test takes here, to compare methods; a live "
         "app would have to fix one in advance.)", ""]
    for title, only_usable in (("Primary: jay main <-> day2, usable takes (mean of both directions)", True),
                               ("Sensitivity: the same with every take, rejected ones included", False)):
        s = {t: sess("jay", DATA, t, only_usable) for t in ("main", "day2")}
        per = {k: [] for k in METHODS}
        detail, now = [], []
        for tr, te in (("main", "day2"), ("day2", "main")):
            out, decision, group = scores(s[tr], s[te])
            for k in METHODS:
                per[k].append(metrics(out[k], decision, group))
            now.append(per["A"][-1])
            detail.append(f"test `{te}` ({describe(s[te])}). Finger-while-hand-moves AUC: "
                          + ", ".join(f"{k} {per[k][-1]['auc:finger+hand']:.2f}" for k in METHODS))
            print(title, "-", te, "done", flush=True)
        m = mean_of(now)
        L += [f"## {title}", "",
              f"The current model as it decides now: flags **{m['decision:hand']:.0%}** of hand-only windows, "
              f"{m['decision:finger']:.0%} of finger windows, {m['decision:finger+hand']:.0%} of finger-while-hand-moves, "
              f"{m.get('decision:gesture', float('nan')):.0%} of gesture windows (gestures: day2 only).", ""]
        L += table({k: mean_of(v) for k, v in per.items()}) + [""] + [f"- {d}" for d in detail] + [""]

    root = ROOT / "shared" / "gavin" / "data"
    if (root / "gavin" / "hand-1").is_dir():
        hand = sess("gavin", root, "hand-1", False)
        extra = [t for tag in ("mount-bare-1", "mount-bare-2", "mount-cloth-1") for t in sess("gavin", root, tag, True)]
        collected = {k: [] for k in METHODS}
        decisions, groups = [], []
        for i, held in enumerate(hand):
            out, decision, group = scores(extra + hand[:i] + hand[i + 1:], [held])
            for k in METHODS:
                collected[k].append(out[k])
            decisions.append(decision)
            groups.append(group)
            print(f"gavin {i + 1}/{len(hand)}", flush=True)
        decision, group = np.concatenate(decisions), np.concatenate(groups)
        per = {k: metrics(np.concatenate(v), decision, group) for k, v in collected.items()}
        m = per["A"]
        L += ["## Second person: gavin, leave one `hand-1` take out (mounts used as extra training data)", "",
              f"{describe(hand)}. Easier than the tests above: the model has seen this mounting. Scores from the "
              "separately trained folds are pooled before thresholds are set.", "",
              f"The current model as it decides now: flags **{m['decision:hand']:.0%}** of hand-only windows, "
              f"{m['decision:finger+hand']:.0%} of finger-while-hand-moves windows.", ""]
        L += table(per) + [""]
    (HERE / "results.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
