#!/usr/bin/env python
"""Experiment 04: why do live and offline finger decisions differ on session day2?

Every model input is measured relative to a "still" reference. Offline it comes from the take's rest period without the
first second (the hand is still settling). The live predictor learned it from the very first sample. This replays every
416/s take through the live feature code with different still references and compares each with (a) the offline
pipeline and (b) the camera labels. Models are tested on a session they were not trained on, plus the published model.

Run with the app venv (needs jay's recordings):  app\\.venv\\Scripts\\python experiments\\04_live_still_baseline\\run.py
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "app"))

import glove  # noqa: E402,F401  (puts testing/fingerMotion on the path)
import analyze  # noqa: E402
from dataio import DATA, load_all  # noqa: E402
from features import build_dataset  # noqa: E402
from finger_live import FingerPredictor  # noqa: E402

warnings.filterwarnings("ignore")
TAGS = ("main", "day2")
EVAL_FROM_S = 3.0       # score only windows after every variant has finished learning its reference
# name -> (seconds skipped at the start, seconds of windows collected); None = the offline reference
VARIANTS = {
    "live, old: from the first sample, 2 s": (0.0, 2.0),
    "live, skip 0.5 s, then 1.5 s": (0.5, 1.5),
    "live, skip 1 s, then 1.5 s": (1.0, 1.5),
    "offline's reference (cannot be done live)": None,
}


def train(recs):
    """The same three-stage training as app/train_fingers.py (stages 1 and 2)."""
    ds = build_dataset(recs, 0.5, 0.1, "cam", 0.15, rich=True)
    fin = ds.y1 == 1
    return dict(fs=float(np.mean([r.fs for r in recs])), win=0.5, hop=0.1, rich=True,
                clf1=analyze._make_clf().fit(ds.X, ds.y1),
                clf2=[analyze._make_clf().fit(ds.X[fin], ds.A[fin, j]) for j in range(5)])


def decide(m, X):
    p1 = m["clf1"].predict(X)
    p2 = np.stack([m["clf2"][j].predict(X) for j in range(5)], axis=1).astype(bool)
    return p1, p2 & (p1 == 1)[:, None]


def live_features(pred, r, ref):
    """Features for every window of a take as the live predictor builds them, with the still reference `ref`."""
    L, hop = int(round(pred.m["win"] * r.fs)), max(1, int(round(pred.m["hop"] * r.fs)))
    sig = np.hstack([r.acc, r.gyr])
    starts = np.arange(0, len(sig) - L + 1, hop)
    segs = [sig[s:s + L][-pred.window_samples:] for s in starts]
    if ref is None:
        pred.base_sig = np.median(sig[r.rest_mask], axis=0)
        learn = [i for i, s in enumerate(starts) if r.rest_mask[s:s + L].all()]
    else:
        skip, collect = ref
        first = int(np.searchsorted(r.t - r.t[0], skip))
        first = int(np.searchsorted(starts, first))
        learn = list(range(first, first + max(5, int(np.ceil(collect / (hop / r.fs) - 1e-9)))))
        pred.base_sig = np.median(np.vstack([segs[i] for i in learn]), axis=0)
    F = np.array([pred._features(s) for s in segs])
    return F - np.median(F[learn], axis=0), starts


def scores(truth1, truthA, p1, act):
    from sklearn.metrics import balanced_accuracy_score, f1_score

    fin = truth1 == 1
    return (balanced_accuracy_score(truth1, p1),
            float(np.mean([f1_score(truthA[:, j], act[:, j], zero_division=0) for j in range(5)])),
            float(np.mean((act[fin] == truthA[fin].astype(bool)).all(axis=1))))


def main():
    import joblib

    sess = {t: [r for r in load_all(DATA, ["jay"], [t]) if r.rate_hz == 416] for t in TAGS}
    published = ROOT / "shared" / "jayzs" / "models" / "fingers_jay.joblib"
    cases = [("trained on main, tested on day2", train(sess["main"]), "day2"),
             ("trained on day2, tested on main", train(sess["day2"]), "main"),
             ("published model (trained on main), tested on day2", joblib.load(published), "day2"),
             ("published model (trained on main), tested on main (its training data)", joblib.load(published), "main")]
    L = ["# 04: the live predictor's still reference", "",
         "All 416/s takes of jay `main` and `day2`; windows from 3 s into each take onward. `agrees with offline` = the "
         "live feature path gives the same decision as the offline pipeline. The other columns score against the camera "
         "labels: stage 1 balanced accuracy (still / finger / other), mean per-finger F1, and exact finger set on finger "
         "windows. Regenerate: `app\\.venv\\Scripts\\python experiments\\04_live_still_baseline\\run.py`.", ""]
    for title, m, tag in cases:
        recs = sess[tag]
        pred = FingerPredictor(432.0, path=published)
        pred.m, pred.fs = m, m["fs"]
        pred.window_samples = int(round(m["win"] * m["fs"]))
        from features import band_edges

        pred.edges = band_edges(m["fs"])
        truth1, truthA, off, got = [], [], [[], []], {v: [[], []] for v in VARIANTS}
        for r in recs:
            ds = build_dataset([r], m["win"], m["hop"], "cam", 0.15, rich=m["rich"])
            feats = {v: live_features(pred, r, ref) for v, ref in VARIANTS.items()}
            starts = next(iter(feats.values()))[1]
            keep = r.t[starts] - r.t[0] >= EVAL_FROM_S
            truth1.append(ds.y1[keep])
            truthA.append(ds.A[keep])
            for store, X in [(off, ds.X[keep])] + [(got[v], feats[v][0][keep]) for v in VARIANTS]:
                p1, act = decide(m, X)
                store[0].append(p1)
                store[1].append(act)
        truth1, truthA = np.concatenate(truth1), np.concatenate(truthA)
        off1, offA = np.concatenate(off[0]), np.concatenate(off[1])
        L += [f"## {title} ({len(truth1)} windows)", "",
              "| still reference | agrees with offline: stage 1 | agrees: finger set | stage 1 bal. acc. | mean finger F1 "
              "| exact set |", "|---|---|---|---|---|---|"]
        for v in VARIANTS:
            p1, act = np.concatenate(got[v][0]), np.concatenate(got[v][1])
            b, f1, ex = scores(truth1, truthA, p1, act)
            L.append(f"| {v} | {np.mean(p1 == off1):.1%} | {np.mean((act == offA).all(axis=1)):.1%} | {b:.3f} | {f1:.3f} "
                     f"| {ex:.3f} |")
        b, f1, ex = scores(truth1, truthA, off1, offA)
        L += [f"| *offline pipeline itself* | | | {b:.3f} | {f1:.3f} | {ex:.3f} |", ""]
        print("\n".join(L[-len(VARIANTS) - 6:]), flush=True)

    L += ["## How still is the first second?", "",
          "Spread of the signal in 0-1 s and 1-3 s of each take (median over takes of the summed per-axis standard "
          "deviation):", "", "| session | accel 0-1 s (g) | accel 1-3 s | gyro 0-1 s (deg/s) | gyro 1-3 s |",
          "|---|---|---|---|---|"]
    for tag in TAGS:
        rows = []
        for r in sess[tag]:
            t = r.t - r.t[0]
            a, b = t < 1.0, (t >= 1.0) & (t < 3.0)
            rows.append([r.acc[a].std(axis=0).sum(), r.acc[b].std(axis=0).sum(),
                         r.gyr[a].std(axis=0).sum(), r.gyr[b].std(axis=0).sum()])
        v = np.median(rows, axis=0)
        L.append(f"| {tag} | {v[0]:.4f} | {v[1]:.4f} | {v[2]:.2f} | {v[3]:.2f} |")
    L.append("")
    (HERE / "results.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L[-7:]))


if __name__ == "__main__":
    main()
