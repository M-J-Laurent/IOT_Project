"""E9 preparation (app venv): windows of the still / hand-only takes of main and day2 (no finger should move), with
the fingers stage 2 picks in them when the session is unseen.  python e9_prep.py <folder with without_<session>.joblib>"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from common import HERE
from dataio import DATA, load_all
import quality

sys.path.insert(0, str(HERE.parents[1] / "app"))
from finger_live import FingerPredictor  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

if __name__ == "__main__":
    models = Path(sys.argv[1])
    for tag in ("main", "day2", "day4", "day5"):
        takes = [r for r in quality.usable(load_all(DATA, ["jay"], [tag]))[0] if r.kind == "hand"]
        raw_all, act_all, take_all, pred = [], [], [], None
        for k, r in enumerate(takes):
            L, hop = int(round(0.5 * r.fs)), max(1, int(round(0.1 * r.fs)))
            starts = np.arange(0, len(r.t) - L + 1, hop)
            late = r.t[starts] - r.t[0] >= 3.0
            sig = np.hstack([r.acc, r.gyr])
            base = np.median(sig[r.rest_mask], axis=0)
            raw = np.stack([np.stack([np.interp(np.linspace(s, s + L - 1, 216), np.arange(s, s + L),
                                                sig[s:s + L, c] - base[c]) for c in range(6)]) for s in starts])
            act = np.zeros((len(starts), 5), bool)
            if tag in ("main", "day2"):               # test sessions need stage 2's answers
                pred = pred or FingerPredictor(r.fs, path=models / f"without_{tag}.joblib")
                pred.reset()
                for i, s in enumerate(starts):
                    with threadpool_limits(limits=1):
                        pred.predict(sig[s:s + L], dt=hop / r.fs)
                    act[i] = pred.active
            raw_all.append(raw[late].astype(np.float32))
            act_all.append(act[late])
            take_all.append(np.full(late.sum(), k))
        np.savez_compressed(HERE / "cache" / f"quiet_{tag}.npz", raw=np.concatenate(raw_all), act=np.concatenate(act_all),
                            take=np.concatenate(take_all))
        print(tag, len(takes), "hand/still takes,", sum(len(x) for x in raw_all), "windows")
