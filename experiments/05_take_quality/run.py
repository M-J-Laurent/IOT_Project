#!/usr/bin/env python
"""Experiment 05: does leaving the "unusable" takes (testing/fingerMotion/quality.py) out of TRAINING help?

Train on one session, test on the other, both directions. The test set is ALWAYS every take of the held-out session,
so the filter cannot look good by removing hard test takes. Control: leave out the same number of randomly chosen takes
of the same kinds. A last row shows what happens if the test takes are filtered too (a different, easier exam).

Run with the fingerMotion venv (needs jay's recordings):  python experiments/05_take_quality/run.py
"""
from __future__ import annotations

import sys
import warnings
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "testing" / "fingerMotion"))

import analyze  # noqa: E402
import quality  # noqa: E402
from dataio import DATA, load_all  # noqa: E402
from features import build_dataset  # noqa: E402

warnings.filterwarnings("ignore")
TAGS = ("main", "day2")
SEEDS = 5


def stack(parts, key):
    return np.concatenate([getattr(p, key) for p in parts])


def score(train, test):
    from sklearn.metrics import balanced_accuracy_score, f1_score

    X, y1, A, D = (stack(train, k) for k in ("X", "y1", "A", "D"))
    Xt, y1t, At, Dt = (stack(test, k) for k in ("X", "y1", "A", "D"))
    p1 = analyze._make_clf().fit(X, y1).predict(Xt)
    fin = y1 == 1
    f1, p2, corr = [], np.zeros_like(At), []
    for j in range(5):
        p2[:, j] = analyze._make_clf().fit(X[fin], A[fin, j]).predict(Xt)
        f1.append(f1_score(At[:, j], p2[:, j] * (p1 == 1), zero_division=0))
        act, m = A[:, j] == 1, At[:, j] == 1
        corr.append(np.corrcoef(analyze._make_reg().fit(X[act], D[act, j]).predict(Xt[m]), Dt[m, j])[0, 1])
    exact = (p2[y1t == 1] == At[y1t == 1]).all(axis=1).mean()
    return np.array([balanced_accuracy_score(y1t, p1), np.mean(f1), exact, np.mean(corr)])


def main():
    sess = {t: load_all(DATA, ["jay"], [t]) for t in TAGS}
    verdict = {r.name: quality.assess(r)["verdict"] for t in TAGS for r in sess[t]}
    data = {r.name: build_dataset([r], 0.5, 0.1, "cam", 0.15, rich=True) for t in TAGS for r in sess[t]}
    results: dict[str, list] = {}
    removed = []
    for train_tag, test_tag in (TAGS, TAGS[::-1]):
        train, test = sess[train_tag], sess[test_tag]
        bad = [r for r in train if verdict[r.name] == "unusable"]
        removed.append(f"`{train_tag}`: {len(bad)} of {len(train)} takes ("
                       + ", ".join(f"{k} {v}" for k, v in sorted(Counter(r.kind for r in bad).items())) + ")")
        everything = [data[r.name] for r in test]
        good_train = [data[r.name] for r in train if verdict[r.name] != "unusable"]
        results.setdefault("train on all takes", []).append(score([data[r.name] for r in train], everything))
        print("done: all", flush=True)
        results.setdefault("train without unusable takes", []).append(score(good_train, everything))
        print("done: filtered", flush=True)
        rand = []
        for seed in range(SEEDS):
            rng = np.random.default_rng(seed)
            drop = set()
            for kind, n in Counter(r.kind for r in bad).items():
                pool = [r.name for r in train if r.kind == kind]
                drop.update(rng.choice(pool, n, replace=False))
            rand.append(score([data[r.name] for r in train if r.name not in drop], everything))
            print(f"done: random removal {seed}", flush=True)
        results.setdefault("_random", []).append(np.array(rand))
        results.setdefault("train without unusable, TEST filtered too", []).append(
            score(good_train, [data[r.name] for r in test if verdict[r.name] != "unusable"]))

    L = ["# 05: does leaving out unusable takes help?", "",
         "jay `main` and `day2`; train on one, test on the other, mean of both directions. Takes removed from training: "
         + "; ".join(removed) + ". Regenerate: `python experiments/05_take_quality/run.py`.", "",
         "| | stage 1 balanced accuracy | mean finger F1 | exact finger set | amount-of-motion correlation |",
         "|---|---|---|---|---|",
         "| **tested on every take of the held-out session** | | | | |"]

    def row(name, v):
        return f"| {name} | " + " | ".join(f"{x:.3f}" for x in v) + " |"

    L.append(row("train on all takes", np.mean(results["train on all takes"], axis=0)))
    L.append(row("train without unusable takes", np.mean(results["train without unusable takes"], axis=0)))
    rand = np.mean(np.stack(results["_random"]), axis=0)     # (seeds, metrics), averaged over directions
    L.append(f"| control: same number removed at random (mean ± sd, {SEEDS} draws) | "
             + " | ".join(f"{m:.3f} ± {s:.3f}" for m, s in zip(rand.mean(axis=0), rand.std(axis=0))) + " |")
    L.append("| **a different exam, not comparable with the rows above** | | | | |")
    L.append(row("train without unusable, TEST filtered too",
                 np.mean(results["train without unusable, TEST filtered too"], axis=0)))
    L.append("")
    (HERE / "results.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
