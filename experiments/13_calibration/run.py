"""Does the app's quick calibration (app/finger_calib.py) help? Uses the app's own predictor and refit code.

For each test session T (main, day2, day3): the model is trained on the OTHER sessions. One single-finger take per finger
from T plays the calibration: only the 7 s the app would use (from 1 s after the movement starts, windows the model sees
as "finger"). Both the uncalibrated and calibrated model are then scored on T's OTHER takes, through FingerPredictor.
Two choices of calibration takes are tried (medium and fast speed).

Differences from real use: each take learns its own still reference (live, calibration and use share one), and the
calibration takes are one-direction curl (50-0-50) paced by a metronome. Nothing here is a live test.

Needs models trained without each session (app/train_fingers.py --tags ... --out <folder>/without_<T>.joblib):
    python experiments/13_calibration/run.py <folder>          (app venv)
Writes results.md here.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "app"))
import glove  # noqa: E402,F401
import quality  # noqa: E402
from dataio import DATA, load_all  # noqa: E402
from features import build_dataset  # noqa: E402
from finger_calib import MOVE_S, SKIP_S, calibrated_model, data_path  # noqa: E402
from finger_live import FingerPredictor  # noqa: E402
from labels import FINGERS  # noqa: E402

warnings.filterwarnings("ignore")


def run_take(path: Path, model: dict, r):
    pred = FingerPredictor(r.fs, path=path)
    pred.m = model
    L, hop = int(round(0.5 * r.fs)), max(1, int(round(0.1 * r.fs)))
    sig = np.hstack([r.acc, r.gyr])
    starts = np.arange(0, len(sig) - L + 1, hop)
    act, rows = np.zeros((len(starts), 5), bool), []
    for k, s in enumerate(starts):
        with threadpool_limits(limits=1):
            pred.predict(sig[s:s + L], dt=hop / r.fs)
        act[k] = pred.active
        rows.append(None if pred.x is None else (pred.p1, pred.x[0, pred.m["finger_features_from"]:]))
    return starts, L, act, rows


def calibration_rows(path, model, r):
    starts, L, _, rows = run_take(path, model, r)
    t = r.t[starts + L - 1]
    moving = np.flatnonzero(r.phase == "MOVE")
    t0 = r.t[moving[0]] + SKIP_S
    return np.array([row[1] for row, ti in zip(rows, t) if row is not None and row[0] == 1
                     and t0 <= ti <= t0 + MOVE_S - SKIP_S], np.float32)


def choose(takes, speed):
    out = []
    for f in FINGERS:
        single = [r for r in takes if r.kind == "finger" and list(r.spec["fingers"]) == [f]]
        best = sorted(single, key=lambda r: (r.spec["fingers"][f] != "50-0-50", r.spec["speed"] != speed, r.name))
        out.append(best[0])
    return out


def score(path, model, takes):
    A_all, act_all, y_all = [], [], []
    for r in takes:
        starts, _, act, _ = run_take(path, model, r)
        ds = build_dataset([r], 0.5, 0.1, "cam", 0.15, rich=False)
        late = r.t[starts] - r.t[0] >= 3.0
        A_all.append(ds.A[late].astype(bool))
        act_all.append(act[late])
        y_all.append(ds.y1[late])
    A, act, y = map(np.concatenate, (A_all, act_all, y_all))
    one = (y == 1) & (A.sum(axis=1) == 1) & act.any(axis=1)
    named = [act[one & A[:, j]][:, j].mean() if (one & A[:, j]).any() else np.nan for j in range(5)]
    return dict(f1=np.mean([f1_score(A[:, j], act[:, j], zero_division=0) for j in range(5)]),
                exact=(act[y == 1] == A[y == 1]).all(axis=1).mean(), asked=np.nanmean(named),
                still=act[y == 0].any(axis=1).mean(), per=named)


def main(models: Path):
    out = ["# 13: the app's quick calibration, tested on recorded sessions", "", __doc__.split("\n\n")[1], "",
           "| test session | calibration takes | windows per finger | | mean finger F1 | exact finger set | names the "
           "right finger | still flagged |", "|---|---|---|---|---|---|---|---|"]
    totals = {"without": [], "calibrated": []}
    for tag in ("main", "day2", "day3"):
        path = models / f"without_{tag}.joblib"
        base = joblib.load(path)
        d = np.load(data_path(path))
        takes = quality.usable(load_all(DATA, ["jay"], [tag]))[0]
        for speed in ("med", "fast"):
            cal = choose(takes, speed)
            rows = [calibration_rows(path, base, r) for r in cal]
            m = calibrated_model(base, d["X"], d["A"], np.vstack(rows),
                                 np.repeat(np.arange(5), [len(x) for x in rows]))
            rest = [r for r in takes if r.name not in {c.name for c in cal}]
            for label, model in (("without", base), ("calibrated", m)):
                s = score(path, model, rest)
                totals[label].append(s)
                line = (f"| {tag} | {speed} | {'/'.join(str(len(x)) for x in rows)} | {label} | {s['f1']:.3f} | "
                        f"{s['exact']:.0%} | {s['asked']:.0%} | {s['still']:.0%} |")
                out.append(line)
                print(line, flush=True)
    out += ["", "## Mean of the six rows each", "",
            "| | mean finger F1 | exact finger set | names the right finger | still flagged | per finger (th/in/mi/ri/pi) |",
            "|---|---|---|---|---|---|"]
    for label, rows in totals.items():
        mean = {k: np.mean([r[k] for r in rows]) for k in ("f1", "exact", "asked", "still")}
        per = np.nanmean([r["per"] for r in rows], axis=0)
        line = (f"| {label} | {mean['f1']:.3f} | {mean['exact']:.0%} | {mean['asked']:.0%} | {mean['still']:.0%} | "
                + " / ".join(f"{v:.0%}" for v in per) + " |")
        out.append(line)
        print(line)
    (HERE / "results.md").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
