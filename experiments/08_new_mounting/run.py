#!/usr/bin/env python
"""Experiment 08: the live test confused the fingers. Is that the live app, or the model on a new mounting?

day3 = each finger alone (15 takes, camera labels, new recorder timing), recorded with the board where it was for the
first live test: moved slightly since day2. The saved app model (trained on main + day2) is scored on it twice, with the
offline features and through the real live predictor. For comparison, models that have seen THIS mounting: for each day3
take, trained on the other 14 (alone, or added to main + day2). The test take itself is never trained on.

Run with the app venv:  app\\.venv\\Scripts\\python experiments\\08_new_mounting\\run.py
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "app"))

import glove  # noqa: E402,F401
import analyze  # noqa: E402
import joblib  # noqa: E402
import quality  # noqa: E402
from dataio import DATA, load_all  # noqa: E402
from features import build_dataset  # noqa: E402
from finger_live import FingerPredictor  # noqa: E402
from labels import FINGERS  # noqa: E402

warnings.filterwarnings("ignore")
EVAL_FROM_S = 3.0
MODEL = ROOT / "app" / "models" / "fingers_jay.joblib"


def train(parts):
    X, y1, A = (np.concatenate([getattr(d, k) for d in parts]) for k in ("X", "y1", "A"))
    fin = y1 == 1
    return dict(clf1=analyze._make_clf().fit(X, y1), clf2=[analyze._make_clf().fit(X[fin], A[fin, j]) for j in range(5)])


def offline(m, X):
    p1 = m["clf1"].predict(X)
    act = np.stack([m["clf2"][j].predict(X) for j in range(5)], axis=1).astype(bool)
    return p1, act & (p1 == 1)[:, None]


def live(pred, r):
    """The real FingerPredictor.predict(), window by window, as the app calls it."""
    L, hop = int(round(pred.m["win"] * r.fs)), max(1, int(round(pred.m["hop"] * r.fs)))
    sig = np.hstack([r.acc, r.gyr])
    pred.reset()
    p1, act = [], []
    for s in range(0, len(sig) - L + 1, hop):
        pred.predict(sig[s:s + L], dt=hop / r.fs)
        p1.append(pred.p1)
        act.append(pred.active.copy())
    return np.array(p1), np.array(act)


def report(title, takes, results):
    """results: per take (truth stage1, truth fingers, predicted stage1, predicted fingers)."""
    from sklearn.metrics import f1_score

    y1, A, p1, act = (np.concatenate([r[i] for r in results]) for i in range(4))
    A = A.astype(bool)
    fin = y1 == 1
    f1 = [f1_score(A[:, j], act[:, j], zero_division=0) for j in range(5)]
    L = [f"## {title}", "",
         f"Finger windows detected as 'finger': **{np.mean(p1[fin] == 1):.0%}**. Still windows left still: "
         f"**{np.mean(p1[y1 == 0] == 0):.0%}**. Exact finger set on finger windows: "
         f"**{np.mean((act[fin] == A[fin]).all(axis=1)):.0%}**. Mean finger F1: **{np.mean(f1):.2f}** ("
         + ", ".join(f"{f} {v:.2f}" for f, v in zip(FINGERS, f1)) + ").", "",
         "Takes of ONE finger: share of its movement windows in which each finger was reported (diagonal = correct).", "",
         "| moved \\ reported | " + " | ".join(FINGERS) + " | nothing |", "|---|" + "---|" * 6]
    for moved in FINGERS:
        idx = [i for i, r in enumerate(takes) if list(r.fingers) == [moved]]
        if not idx:
            continue
        a = np.concatenate([results[i][3][results[i][0] == 1] for i in idx])
        cells = [f"**{v:.0%}**" if f == moved else f"{v:.0%}" for f, v in zip(FINGERS, a.mean(axis=0))]
        L.append(f"| {moved} | " + " | ".join(cells) + f" | {np.mean(~a.any(axis=1)):.0%} |")
    return L + [""]


def main():
    m = joblib.load(MODEL)
    sess = {t: quality.usable(load_all(DATA, ["jay"], [t]))[0] for t in ("main", "day2", "day3")}
    data = {r.name: build_dataset([r], 0.5, 0.1, "cam", 0.15, rich=True) for v in sess.values() for r in v}
    takes = sess["day3"]
    keep = {}
    for r in takes:
        L, hop = int(round(0.5 * r.fs)), max(1, int(round(0.1 * r.fs)))
        starts = np.arange(0, len(r.t) - L + 1, hop)
        keep[r.name] = r.t[starts] - r.t[0] >= EVAL_FROM_S

    def pack(r, p):
        k = keep[r.name]
        return data[r.name].y1[k], data[r.name].A[k], p[0][k], p[1][k]

    older = [data[r.name] for t in ("main", "day2") for r in sess[t]]
    pred = FingerPredictor(432.0, path=MODEL)
    runs = {
        f"A. Saved app model (main + day2), offline features": [pack(r, offline(m, data[r.name].X)) for r in takes],
        f"B. Saved app model, through the live predictor": [pack(r, live(pred, r)) for r in takes],
    }
    print("A, B done", flush=True)
    loo_alone, loo_added = [], []
    for r in takes:
        others = [data[o.name] for o in takes if o is not r]
        loo_alone.append(pack(r, offline(train(others), data[r.name].X)))
        loo_added.append(pack(r, offline(train(older + others), data[r.name].X)))
        print(f"left out {len(loo_alone)}/{len(takes)}", flush=True)
    runs["C. Trained only on the OTHER day3 takes (same mounting)"] = loo_alone
    runs["D. main + day2 + the other day3 takes"] = loo_added

    L = ["# 08: wrong fingers in the live test - app problem or mounting problem?", "",
         f"{len(takes)} usable takes in `day3` (each finger alone, 3 paths, medium speed, 5 reps). Windows from "
         f"{EVAL_FROM_S:g} s into each take. Saved model: trained {m['trained']} on {m['n_recordings']} takes of main + "
         "day2 (which have the old recorder timing). C and D have each seen only 2 other takes of the tested finger. "
         "Regenerate: `app\\.venv\\Scripts\\python experiments\\08_new_mounting\\run.py`.", ""]
    for title, res in runs.items():
        L += report(title, takes, res)
    (HERE / "results.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
