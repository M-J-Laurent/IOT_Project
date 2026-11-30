#!/usr/bin/env python
"""Experiment 07: which model changes make "which finger" work better on a session the model has not seen?

CHOOSE on jay main <-> day2 only (train on one, test on the other). CONFIRM on data that played no part in the choice:
  * jay day3 (train main + day2): new board position, and the only session with the corrected recorder timing
  * gavin mount-bare-1 / mount-bare-2 / mount-cloth-1 (leave one out): other person, other computer, beep labels
Rule fixed before running: take the highest mean finger F1 on the choosing data; keep the current model unless something
beats it by more than 0.01.

  python experiments/07_model_changes/run.py [--gavin <folder holding gavin/<session>/...>]
Run with the fingerMotion venv. Gavin's sessions are in shared/gavin/data once his branch is merged; before that:
  git archive origin/gavin/report-eval shared/gavin/data | tar -x -C <some folder>
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import warnings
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
DEV = [(("main",), "day2"), (("day2",), "main")]
GAVIN_TAGS = ("mount-bare-1", "mount-bare-2", "mount-cloth-1")
CAMERA_LATENCY_S = -0.02     # median camera delay measured with the corrected recorder (day3)
FEATURES = ("current", "bands only", "position-tolerant", "current + position-tolerant")
MODELS = ("gradient boosting", "SVM (RBF)", "extra trees", "logistic regression")
RULES = ("current", "at least one finger", "balanced classes")
BASELINE = ("current", "gradient boosting", "current", 0.5)


# ----------------------------------------------------------------------------- data
def tolerant_features(r, win_s):
    """Numbers that do not depend on which way the board's axes point: sizes of the movement and the SHAPE of its
    spread (eigenvalues of the covariance), for accel and gyro separately. Normalised by the take's still windows."""
    L, hop = int(round(win_s * r.fs)), max(1, int(round(0.1 * r.fs)))
    base = np.median(np.hstack([r.acc, r.gyr])[r.rest_mask], axis=0)
    starts = np.arange(0, len(r.t) - L + 1, hop)
    out = []
    for s in starts:
        row = []
        for x, b in ((r.acc[s:s + L], base[:3]), (r.gyr[s:s + L], base[3:])):
            mag = np.linalg.norm(x - b, axis=1)
            raw = np.linalg.norm(x, axis=1)
            third = max(1, L // 3)
            ev = np.sort(np.linalg.eigvalsh(np.cov(x.T)))[::-1]
            ev = np.maximum(ev, 1e-12)
            row += [mag.mean(), mag.std(), mag.max(), raw.std(), np.linalg.norm(x[-third:].mean(0) - x[:third].mean(0)),
                    np.log10(ev.sum()), ev[1] / ev.sum(), ev[2] / ev.sum()]
        out.append(row)
    out = np.array(out)
    still = np.array([r.rest_mask[s:s + L].all() for s in starts])
    return out - np.median(out[still], axis=0) if still.sum() >= 3 else out


def shift_camera_labels(r, session_median):
    """Old recordings: the movement start was placed by arrival time, so camera labels sit early by a per-take amount.
    Move them later by (CAMERA_LATENCY_S - measured camera delay). Takes with a weak match use the session's median."""
    c = r.meta.get("stats", {}).get("cam", {})
    delay = c["delay_s"] if c.get("delay_corr", 0) >= 0.6 else session_median
    shift = float(np.clip(CAMERA_LATENCY_S - delay, 0.0, 0.22))
    original = r.cam_positions
    r.cam_positions = lambda anchor=True: np.stack(
        [np.interp(r.t - shift, r.t, original(anchor)[:, j]) for j in range(5)], axis=1)
    return shift


def take_data(r, win_s):
    ds = build_dataset([r], win_s, 0.1, "cam", 0.15, rich=True)
    L, hop = int(round(win_s * r.fs)), max(1, int(round(0.1 * r.fs)))
    starts = np.arange(0, len(r.t) - L + 1, hop)
    return dict(X=ds.X, T=tolerant_features(r, win_s), y1=ds.y1, A=ds.A, late=r.t[starts] - r.t[0] >= 3.0)


def load_sessions(source, win_s, correct_timing=False):
    subject, root, tag = source
    recs = quality.usable(load_all(Path(root), [subject], [tag]))[0]
    if correct_timing and any(r.has_cam for r in recs):
        good = [r.meta["stats"]["cam"]["delay_s"] for r in recs
                if r.meta.get("stats", {}).get("cam", {}).get("delay_corr", 0) >= 0.6]
        for r in recs:
            if r.has_cam and r.meta.get("timing") != "board":
                shift_camera_labels(r, float(np.median(good)))
                if hasattr(r, "_truth_auto"):
                    del r._truth_auto
    return [take_data(r, win_s) for r in recs]


def matrix(takes, features, key=None, late_only=False):
    pick = (lambda d, a: a[d["late"]]) if late_only else (lambda d, a: a)
    if key:
        return np.concatenate([pick(d, d[key]) for d in takes])
    blocks = {"current": lambda d: d["X"], "bands only": lambda d: d["X"][:, :64],
              "position-tolerant": lambda d: np.hstack([d["X"][:, 48:64], d["T"]]),     # 48:64 = axis-summed bands
              "current + position-tolerant": lambda d: np.hstack([d["X"], d["T"]])}
    return np.concatenate([pick(d, blocks[features](d)) for d in takes])


# ----------------------------------------------------------------------------- models
def make(model, balanced):
    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    w = "balanced" if balanced else None
    if model == "gradient boosting":
        return HistGradientBoostingClassifier(max_iter=80, max_depth=4, learning_rate=0.1, random_state=0, class_weight=w)
    if model == "SVM (RBF)":
        return make_pipeline(StandardScaler(), SVC(C=1.0, gamma="scale", class_weight=w, cache_size=500))
    if model == "extra trees":
        return ExtraTreesClassifier(n_estimators=200, min_samples_leaf=5, max_features="sqrt", random_state=0,
                                    class_weight=w, n_jobs=1)
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000, class_weight=w))


def confidence(clf, X):
    """Higher = more sure the finger is moving; used only to pick the most likely finger."""
    return clf.decision_function(X) if hasattr(clf, "decision_function") else clf.predict_proba(X)[:, 1]


def evaluate(train, test, features, model, late_only=False):
    """One training run, scored with all three decision rules."""
    from sklearn.metrics import balanced_accuracy_score, f1_score

    X, y1, A = matrix(train, features), matrix(train, None, "y1"), matrix(train, None, "A")
    Xt = matrix(test, features, late_only=late_only)
    y1t, At = matrix(test, None, "y1", late_only), matrix(test, None, "A", late_only).astype(bool)
    fin = y1 == 1
    out = {}
    for balanced in (False, True):
        first = make(model, balanced).fit(X, y1)
        p1 = first.predict(Xt)
        act, conf = np.zeros_like(At), np.zeros(At.shape)
        for j in range(5):
            clf = make(model, balanced).fit(X[fin], A[fin, j])
            act[:, j], conf[:, j] = clf.predict(Xt).astype(bool), confidence(clf, Xt)
        for rule in (("balanced classes",) if balanced else ("current", "at least one finger")):
            a = act & (p1 == 1)[:, None]
            if rule == "at least one finger":
                none = (p1 == 1) & ~a.any(axis=1)
                a[none, conf[none].argmax(axis=1)] = True
            truth_fin = y1t == 1
            seen = np.unique(y1t)
            out[rule] = dict(
                f1=float(np.mean([f1_score(At[:, j], a[:, j], zero_division=0) for j in range(5)])),
                exact=float((a[truth_fin] == At[truth_fin]).all(axis=1).mean()),
                nothing=float((~a[truth_fin].any(axis=1)).mean()),
                false_finger=float(a[~truth_fin].any(axis=1).mean()),
                stage1=float(balanced_accuracy_score(y1t, p1)) if len(seen) > 1 else float("nan"))
    return out


def job(args):
    split_name, train_src, test_src, features, model, win, correct = args
    train = [d for s in train_src for d in load_cached(s, win, correct)]
    test = [d for s in test_src for d in load_cached(s, win, False)]
    return args, evaluate(train, test, features, model, late_only=True)


_cache: dict = {}


def load_cached(source, win, correct):
    key = (source, win, correct)
    if key not in _cache:
        _cache[key] = load_sessions(source, win, correct)
    return _cache[key]


def run_jobs(jobs, label):
    t0, res = time.time(), {}
    with ProcessPoolExecutor(max_workers=max(1, min(len(jobs), (os.cpu_count() or 2) - 4))) as pool:
        for args, out in pool.map(job, jobs):
            res[args] = out
            print(f"{label}: {len(res)}/{len(jobs)} ({time.time() - t0:.0f} s)", flush=True)
    return res


def average(rows):
    return {k: float(np.nanmean([r[k] for r in rows])) for k in rows[0]}


COLS = ("f1", "exact", "nothing", "false_finger", "stage1")
HEAD = "| mean finger F1 | exact finger set | no finger reported (during finger movement) | a finger reported when none moved | stage 1 bal. acc. |"


def line(label, m):
    return (f"| {label} | **{m['f1']:.3f}** | {m['exact']:.0%} | {m['nothing']:.0%} | {m['false_finger']:.0%} | "
            + ("-" if np.isnan(m["stage1"]) else f"{m['stage1']:.2f}") + " |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gavin", default=str(ROOT / "shared" / "gavin" / "data"))
    a = ap.parse_args()
    jay = lambda tag: ("jay", str(DATA), tag)
    gav = lambda tag: ("gavin", a.gavin, tag)
    dev = [(f"dev {te}", tuple(jay(t) for t in tr), (jay(te),)) for tr, te in DEV]

    # step 1: features x classifier x decision rule, window 0.5 s
    jobs = [(n, tr, te, f, m, 0.5, False) for n, tr, te in dev for f in FEATURES for m in MODELS]
    res = run_jobs(jobs, "choose")
    table = {}
    for f in FEATURES:
        for m in MODELS:
            for rule in RULES:
                table[f, m, rule, 0.5] = average([res[n, tr, te, f, m, 0.5, False][rule] for n, tr, te in dev])
    # step 2: window length for the three best 0.5 s combinations and the current one
    top = sorted(table, key=lambda k: -table[k]["f1"])[:3]
    cands = list(dict.fromkeys([k[:2] for k in top] + [BASELINE[:2]]))
    jobs = [(n, tr, te, f, m, 1.0, False) for n, tr, te in dev for f, m in cands]
    res = run_jobs(jobs, "window")
    for f, m in cands:
        for rule in RULES:
            table[f, m, rule, 1.0] = average([res[n, tr, te, f, m, 1.0, False][rule] for n, tr, te in dev])
    ranked = sorted(table, key=lambda k: -table[k]["f1"])
    best = ranked[0] if table[ranked[0]]["f1"] > table[BASELINE]["f1"] + 0.01 else BASELINE
    best05 = next(k for k in ranked if k[3] == 0.5)
    chosen = list(dict.fromkeys([BASELINE, best05, best]))

    def name(k):
        return "current model" if k == BASELINE else f"{k[1]}, features: {k[0]}, rule: {k[2]}, {k[3]:g} s window"

    # step 3: confirm on untouched data
    day3 = ("day3", (jay("main"), jay("day2")), (jay("day3"),))
    gsplits = [(f"gavin {t}", tuple(gav(o) for o in GAVIN_TAGS if o != t), (gav(t),)) for t in GAVIN_TAGS]
    have_gavin = all((Path(a.gavin) / "gavin" / t).is_dir() for t in GAVIN_TAGS)
    jobs = [(n, tr, te, k[0], k[1], k[3], False) for n, tr, te in [day3] + (gsplits if have_gavin else []) for k in chosen]
    jobs += [(day3[0], day3[1], day3[2], k[0], k[1], k[3], True) for k in chosen]       # step 4: corrected old labels
    jobs = list(dict.fromkeys(jobs))
    res = run_jobs(jobs, "confirm")

    L = ["# 07: model changes for \"which finger\"", "",
         "Unusable takes left out; windows from 3 s into each test take. Windows with different lengths are different "
         "exams (a 1 s window also answers about 0.25 s later). Regenerate: `python experiments/07_model_changes/run.py`.",
         "", "Rule fixed before running: highest mean finger F1 on the choosing data; the current model stays unless beaten "
         "by more than 0.01.", "",
         f"## 1. Choosing (jay main <-> day2, mean of both directions): {len(table)} combinations", "",
         "Top 10 and the current model. All combinations were compared on the same two sessions, so the top score is "
         "optimistic by construction; section 2 is the check.", "", "| combination " + HEAD, "|---|---|---|---|---|---|"]
    L += [line(name(k), table[k]) for k in ranked[:10]]
    if BASELINE not in ranked[:10]:
        L.append(line(f"current model (rank {ranked.index(BASELINE) + 1})", table[BASELINE]))
    L += ["", "### One change at a time from the current model (0.5 s)", "", "| change " + HEAD, "|---|---|---|---|---|---|",
          line("none (current)", table[BASELINE])]
    L += [line(f"features: {f}", table[f, BASELINE[1], "current", 0.5]) for f in FEATURES[1:]]
    L += [line(f"classifier: {m}", table[BASELINE[0], m, "current", 0.5]) for m in MODELS[1:]]
    L += [line(f"rule: {r}", table[BASELINE[0], BASELINE[1], r, 0.5]) for r in RULES[1:]]
    if (BASELINE[0], BASELINE[1], "current", 1.0) in table:
        L.append(line("window: 1 s", table[BASELINE[0], BASELINE[1], "current", 1.0]))
    L += ["", f"**Chosen by the rule: {name(best)}.**", "",
          "## 2. Confirmation on data that played no part in the choice", ""]
    L += ["### jay day3 (trained on main + day2; board moved slightly; each finger alone, so little non-finger data)", "",
          "| model " + HEAD, "|---|---|---|---|---|---|"]
    L += [line(name(k), res[day3[0], day3[1], day3[2], k[0], k[1], k[3], False][k[2]]) for k in chosen]
    if have_gavin:
        L += ["", "### gavin, three mounts of the back of the hand, leave one out (mean of 3; beep labels)", "",
              "| model " + HEAD, "|---|---|---|---|---|---|"]
        L += [line(name(k), average([res[n, tr, te, k[0], k[1], k[3], False][k[2]] for n, tr, te in gsplits]))
              for k in chosen]
    L += ["", "## 3. Correcting the old labels' timing (train main + day2, test day3, whose timing is right)", "",
          "| model and training labels " + HEAD, "|---|---|---|---|---|---|"]
    for k in chosen:
        for correct, text in ((False, "labels as recorded"), (True, "labels shifted by each take's camera delay")):
            L.append(line(f"{name(k)} - {text}", res[day3[0], day3[1], day3[2], k[0], k[1], k[3], correct][k[2]]))
    L.append("")
    (HERE / "results.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
