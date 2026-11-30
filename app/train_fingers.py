#!/usr/bin/env python3
"""Train the fingerMotion 3-stage models on the data in app/finger_data/ and save them for the live app.

  python train_fingers.py --subject gavin
  python train_fingers.py --subject jay --model boost ...      the earlier model, to compare the two live
  python train_fingers.py --subject jay --data ../testing/fingerMotion/data     # train on the fingerMotion recordings

1. scores them first with the fingerMotion scoring code (analyze.py baseline, unchanged), so you see how good they are
2. trains the same models on all the data and saves them to app/models/fingers_<subject>.joblib
Then:  python glovesense.py live --fingers trained
"""
from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import numpy as np

import glove  # noqa: F401  (puts testing/fingerMotion on the import path)
import analyze  # testing/fingerMotion/analyze.py
import quality
from dataio import load_all
from features import build_dataset

HERE = Path(__file__).resolve().parent
DATA = HERE / "finger_data"
MODELS = HERE / "models"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subject", required=True)
    ap.add_argument("--tags", help="comma list (default: all)")
    ap.add_argument("--data", default=str(DATA), help="recordings folder (default: app/finger_data)")
    ap.add_argument("--rate", type=int, default=416,
                    help="only use recordings made at this sensor rate (the live app runs at 416); features depend on it")
    ap.add_argument("--win", type=float, default=0.5)
    ap.add_argument("--hop", type=float, default=0.1)
    ap.add_argument("--rich", action=argparse.BooleanOptionalAction, default=True,
                    help="signed/orientation features (fingerMotion default). --no-rich = band powers only, "
                         "less thrown off by turning the hand, usually less accurate")
    ap.add_argument("--out", help="save the model to this file instead of app/models/ (which makes it the app's default)")
    ap.add_argument("--model", choices=["mix", "trees", "boost"], default="mix",
                    help="mix (default): trees decide IF a finger moves, trees + logistic regression on 1.5 s of "
                         "between-axis features decide WHICH (experiments/12_overnight). trees: the previous model, "
                         "extra trees for both steps (experiments/07). boost: the earlier gradient boosting model")
    ap.add_argument("--include-unusable", action="store_true", help="also train on takes rated unusable")
    ap.add_argument("--no-score", action="store_true", help="skip the cross-validated scores")
    a = ap.parse_args()
    warnings.filterwarnings("ignore")

    tags = a.tags.split(",") if a.tags else None
    data = Path(a.data).resolve()
    every = load_all(data, [a.subject], tags)
    recs = [r for r in every if r.rate_hz == a.rate]
    if len(recs) < len(every):
        print(f"Using {len(recs)} of {len(every)} recordings (the others were made at a different rate than {a.rate}).")
    if recs and not a.include_unusable:
        recs, bad = quality.usable(recs)
        if bad:
            print(f"Leaving out {len(bad)} takes rated unusable (why: python ../testing/fingerMotion/quality.py; "
                  "keep them: --include-unusable).")
    if not recs:
        raise SystemExit(f"No {a.rate}-per-second recordings for '{a.subject}' in {data}. "
                         "Record some with finger_record.py first (or pass --rate).")
    if not any(r.kind in ("finger", "finger+hand") for r in recs):
        raise SystemExit("No finger recordings yet (run: python finger_record.py session single ...).")

    if a.model in ("trees", "mix") and not a.no_score:
        print(f"(No scores are computed for --model {a.model} here: see experiments/07 and 12 for tests on unseen "
              "sessions. --model boost prints the baseline scores.)")
        a.no_score = True
    if not a.no_score:
        print("=" * 30, "scores (out-of-fold, fingerMotion's analyze.py)", "=" * 30)
        analyze.DATA = data
        analyze.load_all = lambda *args, **kw: [r for r in load_all(*args, **kw) if r.rate_hz == a.rate]
        analyze.cmd_baseline(argparse.Namespace(subject=a.subject, tags=a.tags, cv="recording", labels="cam",
                                                prior=False, rich=a.rich, win=a.win, hop=a.hop, lag=0.15,
                                                include_unusable=a.include_unusable))
        print("=" * 90)

    print("\nTraining on everything...")
    mix = a.model == "mix"
    trees = a.model in ("trees", "mix")
    ds = build_dataset(recs, a.win, a.hop, "cam", 0.15, rich=a.rich, shape=trees, history=mix)
    n_old = 64 + (24 if a.rich else 0)                  # band power (+ signed) features, before the 16 shape ones
    n_gate = n_old + 16 if trees else ds.X.shape[1]     # stage 1's features (mix: not the history ones)
    n_reg = n_old if trees else ds.X.shape[1]           # stage 3 stays on the features it was tested with

    def classifier(X, y):
        if not trees:
            return analyze._make_clf().fit(X, y)
        from sklearn.ensemble import ExtraTreesClassifier
        # 100 trees: scores within 0.002 of 200 at half the size and time (experiments/07_model_changes/smaller.md)
        c = ExtraTreesClassifier(n_estimators=100, min_samples_leaf=5, max_features="sqrt", random_state=0, n_jobs=-1)
        c.fit(X, y)
        c.n_jobs = 1                                    # live: one row at a time, extra threads only add overhead
        return c

    def finger_models(X, y):
        if not mix:
            return classifier(X, y)
        from finger_calib import fit_finger_models       # shared with the live calibration step
        return fit_finger_models(X[:, n_old:].astype(np.float32), y)   # board-position-tolerant + history features

    clf1 = classifier(ds.X[:, :n_gate], ds.y1) if len(np.unique(ds.y1)) > 1 else None
    fin = ds.y1 == 1
    clf2, reg3 = [], []
    for j in range(5):
        y = ds.A[fin, j]
        clf2.append(finger_models(ds.X[fin], y) if len(np.unique(y)) > 1 else None)
        act = ds.A[:, j] == 1
        reg3.append(analyze._make_reg().fit(ds.X[act, :n_reg], ds.D[act, j]) if act.sum() > 10 else None)
    if clf1 is None:
        raise SystemExit("Need both still and finger windows to train (record 'session single' and 'session hand').")
    fs = float(np.mean([r.fs for r in recs]))
    model = dict(fs=fs, win=a.win, hop=a.hop, rich=a.rich, clf1=clf1, clf2=clf2, reg3=reg3, n_features=ds.X.shape[1],
                 shape=trees, pick_one=trees, reg_features=n_reg, model=a.model, history=mix,
                 stage1_features=n_gate if mix else None, finger_features_from=n_old if mix else None,
                 subject=a.subject, n_recordings=len(recs), n_windows=len(ds.X), trained=time.strftime("%Y-%m-%d %H:%M"))
    import joblib
    MODELS.mkdir(exist_ok=True)
    suffix = {"trees": "_trees", "mix": "_mix", "boost": ""}[a.model]
    out = Path(a.out) if a.out else MODELS / f"fingers_{a.subject}{suffix}.joblib"
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out, compress=3)
    if mix:                                             # the live calibration step refits from these (finger_calib.py)
        from finger_calib import data_path
        np.savez_compressed(data_path(out), X=ds.X[fin, n_old:].astype(np.float32), A=ds.A[fin].astype(np.int8))
    missing = [f for f, c in zip(analyze.FINGERS, clf2) if c is None]
    print(f"Saved {out.name}: {len(recs)} recordings, {len(ds.X)} windows, measured {fs:.0f} samples/s"
          + (f". No 'which finger' model for: {', '.join(missing)} (record more of those)" if missing else ""))
    print(f"File size {out.stat().st_size / 1e6:.1f} MB. Now run:  python glovesense.py live --fingers trained")


if __name__ == "__main__":
    main()
