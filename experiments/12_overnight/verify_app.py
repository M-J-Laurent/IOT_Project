"""E16: does the model as built into the APP (finger_live.FingerPredictor) behave like the experiment's?
Run with the app venv (no PyTorch needed). Reads only; models are trained into the scratchpad."""
import json
import subprocess
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "app"))
import glove  # noqa: E402,F401
import camera_eval as ce  # noqa: E402
import joblib  # noqa: E402
import quality  # noqa: E402
from dataio import DATA, load_all  # noqa: E402
from features import build_dataset  # noqa: E402
from finger_live import FingerPredictor, decide  # noqa: E402
from labels import FINGERS  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

warnings.filterwarnings("ignore")
SCRATCH = Path(r"C:\Users\jayzs\AppData\Local\Temp\claude\bebc777fa99757ba\286be796-1403-4378-83fe-bdbdf711c7c2\scratchpad\verify_mix")
CANDIDATE = HERE / "models" / "fingers_jay_overnight_mix.joblib"
SESSIONS = ("main", "day2", "day3", "day4", "day5")


def train(kind, tags, out):
    if not out.exists():
        subprocess.run([sys.executable, "train_fingers.py", "--subject", "jay", "--data", str(DATA), "--tags", ",".join(tags),
                        "--model", kind, "--out", str(out), "--no-score"], cwd=ROOT / "app", check=True,
                       capture_output=True)
    return out


def run_predictor(path, r):
    pred = FingerPredictor(r.fs, path=path)
    L, hop = int(round(0.5 * r.fs)), max(1, int(round(0.1 * r.fs)))
    sig = np.hstack([r.acc, r.gyr])
    starts = np.arange(0, len(sig) - L + 1, hop)
    act, p1, ms = np.zeros((len(starts), 5), bool), np.zeros(len(starts), int), []
    for k, s in enumerate(starts):
        t0 = time.perf_counter()
        pred.predict(sig[s:s + L], dt=hop / r.fs)
        if pred.base_feat is not None:
            ms.append(1000 * (time.perf_counter() - t0))
        act[k], p1[k] = pred.active, pred.p1
    return pred, starts, L, act, p1, ms


def main():
    from threadpoolctl import threadpool_limits

    limit = threadpool_limits(limits=1)          # as the app's finger worker does
    out = ["# E16: the app implementation, checked", ""]
    # 1. live vs offline agreement + speed (candidate, replaying recordings)
    m = joblib.load(CANDIDATE)
    same1 = same2 = n = 0
    times = []
    for r in quality.usable(load_all(DATA, ["jay"], ["day3", "day5"]))[0][::3]:
        pred, starts, L, act, p1, ms = run_predictor(CANDIDATE, r)
        times += ms
        ds = build_dataset([r], 0.5, 0.1, "cam", 0.15, rich=True, shape=True, history=True)
        for k, s in enumerate(starts):
            if r.t[s] - r.t[0] >= 3.5:
                off1, off2 = decide(m, ds.X[k:k + 1])
                same1 += int(p1[k] == off1)
                same2 += int(np.array_equal(act[k], off2))
                n += 1
    out += [f"- Live predictor vs offline features on replayed recordings: stage 1 agrees {same1 / n:.1%}, finger set "
            f"{same2 / n:.1%} ({n} windows).",
            f"- Time per prediction: median {np.median(times):.1f} ms, 95th percentile {np.percentile(times, 95):.1f} ms "
            "(budget 100 ms).", ""]
    print("\n".join(out), flush=True)

    # 2. unseen sessions through the real predictor
    rows = {k: {} for k in ("trees", "mix")}
    for test in ("main", "day2", "day3"):
        for kind in rows:
            path = train(kind, [t for t in SESSIONS if t != test], SCRATCH / f"{kind}_without_{test}.joblib")
            truth, got, y1s, one_truth, one_named = [], [], [], [], []
            for r in quality.usable(load_all(DATA, ["jay"], [test]))[0]:
                _, starts, L, act, _, _ = run_predictor(path, r)
                ds = build_dataset([r], 0.5, 0.1, "cam", 0.15, rich=False)
                late = r.t[starts] - r.t[0] >= 3.0
                truth.append(ds.A[late].astype(bool))
                got.append(act[late])
                y1s.append(ds.y1[late])
            A, act, y1 = np.concatenate(truth), np.concatenate(got), np.concatenate(y1s)
            one = (y1 == 1) & (A.sum(axis=1) == 1) & act.any(axis=1)
            named = [(act[one & A[:, j]][:, j]).mean() for j in range(5)]
            rows[kind][test] = dict(f1=np.mean([f1_score(A[:, j], act[:, j], zero_division=0) for j in range(5)]),
                                    exact=(act[y1 == 1] == A[y1 == 1]).all(axis=1).mean(),
                                    asked=np.mean(named), still=act[y1 == 0].any(axis=1).mean())
            print("unseen", test, kind, {k: round(float(v), 3) for k, v in rows[kind][test].items()}, flush=True)
    sec = ["## Unseen session, through the app's predictor (mean of main, day2, day3)", "",
           "| model | mean finger F1 | exact finger set | names the right finger (when it names any) | still flagged |",
           "|---|---|---|---|---|"]
    for kind, label in (("trees", "current app design"), ("mix", "candidate (mix)")):
        a = {k: np.mean([rows[kind][t][k] for t in rows[kind]]) for k in ("f1", "exact", "asked", "still")}
        sec.append(f"| {label} | {a['f1']:.3f} | {a['exact']:.0%} | {a['asked']:.0%} | {a['still']:.0%} |")
    out += sec + [""]

    # 3. the live runs through the app's predictor (already used once in E15: this checks the implementation)
    sec = ["## The three live runs through the app's predictor, scored against the instruction", "",
           "| model | asked finger among those named (single-finger windows) | instructions whose most-picked answer "
           "includes the asked finger | most-picked answer is exactly it | hand only: finger reported | still: reported "
           "| index+hand: names index |", "|---|---|---|---|---|---|---|"]
    detail = []
    for label, path in (("current default (trees5)", ROOT / "app" / "models" / "fingers_jay_trees5.joblib"),
                        ("candidate (mix)", CANDIDATE)):
        hit, incl, exact, total, hand, still, idx, picks = [[] for _ in range(5)], 0, 0, 0, [], [], [], []
        for run in sorted((ROOT / "app" / "eval_runs").iterdir()):
            script = json.loads((run / "script.json").read_text())["script"]
            r = load_all(run)[0]
            _, starts, L, act, _, _ = run_predictor(path, r)
            step = ce.window_steps(r, script, starts, L)
            for i, s in enumerate(script):
                sel = step == i
                if not sel.any():
                    continue
                if s["kind"] == "finger":
                    j = FINGERS.index(s["asked"][0])
                    hit[j] += list(act[sel & act.any(axis=1)][:, j])
                    picked = Counter(ce.names(a) for a in act[sel]).most_common(1)[0][0]
                    total += 1
                    incl += s["asked"][0] in picked.split("+")
                    exact += picked == s["asked"][0]
                    picks.append(f"{s['asked'][0]}->{picked}")
                elif s["kind"] == "hand":
                    hand += list(act[sel].any(axis=1))
                elif s["kind"] in ("still", "relax"):
                    still += list(act[sel].any(axis=1))
                elif s["kind"] == "finger+hand":
                    idx += list(act[sel & act.any(axis=1)][:, 1])
        per = [np.mean(h) if h else np.nan for h in hit]
        sec.append(f"| {label} | {np.nanmean(per):.0%} (" + " ".join(f"{f[:2]} {v:.0%}" for f, v in zip(FINGERS, per))
                   + f") | {incl}/{total} | {exact}/{total} | {np.mean(hand):.0%} | {np.mean(still):.0%} | "
                   + (f"{np.mean(idx):.0%}" if idx else "-") + " |")
        detail.append(f"- {label}: " + ", ".join(picks))
    out += sec + [""] + detail + [""]
    text = "\n".join(out)
    (HERE / "app_check.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
