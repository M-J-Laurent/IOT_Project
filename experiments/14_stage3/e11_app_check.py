"""E11 (app venv): the numpy network in the app (app/curl_net.py) against PyTorch, and through the app's own live
predictor on day3 with the model that did not learn from day3.   python e11_app_check.py <scratch folder>"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from common import FINGERS, HERE, finger_takes
from lib import load

sys.path.insert(0, str(HERE.parents[1] / "app"))
from curl_net import CurlNet  # noqa: E402
from finger_live import FingerPredictor, latest_model  # noqa: E402

if __name__ == "__main__":
    folder = Path(sys.argv[1])
    net = CurlNet(folder / "curl_without_day3.npz")
    d, g = load("day3"), np.load(HERE / "cache" / "gate_day3.npz")
    torch_pred = np.load(folder / "torch_pred_day3.npy")
    mine = np.array([net.raw(x) for x in d["raw"]])
    print(f"numpy vs PyTorch on {len(mine)} windows: largest difference {np.abs(mine - torch_pred).max():.5f}")

    pred = None
    shown, ms = [], []
    for r in finger_takes("day3"):
        pred = pred or FingerPredictor(r.fs, path=latest_model(), mode="position")
        pred.curl = net
        pred.reset()
        L, hop = int(round(0.5 * r.fs)), max(1, int(round(0.1 * r.fs)))
        sig = np.hstack([r.acc, r.gyr])
        starts = np.arange(0, len(sig) - L + 1, hop)
        pos = np.zeros((len(starts), 5))
        for k, s in enumerate(starts):
            t0 = time.perf_counter()
            with threadpool_limits(limits=1):
                pos[k] = pred.predict(sig[s:s + L], dt=hop / r.fs)
            ms.append(1000 * (time.perf_counter() - t0))
        shown.append(2 * (pos[r.t[starts] - r.t[0] >= 3.0] - 0.5))           # back to the linear scale
    p, want = np.concatenate(shown), g["want"].astype(bool)
    ref = np.where(want, np.clip(g["pos"], -1.0, 0.5), 0.0)
    nmse = np.mean([np.mean((p[:, j] - ref[:, j]) ** 2) / np.var(ref[:, j]) for j in range(5)])
    rest = np.mean([np.mean(ref[:, j] ** 2) / np.var(ref[:, j]) for j in range(5)])
    print(f"through the app's predictor, day3: NMSE all five {nmse:.2f} (never move {rest:.2f}; experiment 0.85); "
          f"unmoved fingers {np.abs(p[~want]).mean():.1%} of a curl from rest")
    print(f"time per update (finger model + curl network): median {np.median(ms):.1f} ms, p95 {np.percentile(ms, 95):.1f} ms")
