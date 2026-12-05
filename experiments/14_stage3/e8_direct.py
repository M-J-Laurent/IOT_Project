"""E8: instead of adding up changes, ask the network for the finger's position at the end of the window.

Positions on the linear scale (0 = rest, -1 = full curl), the same network and settings as E6 (fixed before running).
Scored like E7 on the fingers each take was meant to move, over whole takes, against "always at rest". Also scored
after a causal 0.3 s average. "gated": shown only while stage 2 picks that finger, otherwise at rest.
Run with the PyTorch environment, after e7_position.py (uses its cache).
"""
from __future__ import annotations

import numpy as np

import e5_cnn
from common import HERE, SESSIONS
from lib import load

CHOSEN = dict(epochs=20, width=32, augment=True)


def with_position(tag: str) -> dict:
    d, g = dict(load(tag)), np.load(HERE / "cache" / f"gate_{tag}.npz")
    d["P"] = np.clip(g["pos"], -1.0, 0.5).astype(np.float32)
    d["M"] = g["want"].astype(bool)               # every window of a take, for the fingers it was meant to move
    d["act"] = g["act"].astype(bool)
    return d


def smooth(p, take, n=3):
    return np.array([p[max(0, k - n + 1):k + 1][take[max(0, k - n + 1):k + 1] == take[k]].mean(axis=0)
                     for k in range(len(p))])


def score(p, y, want):
    err, nmse, corr = [], [], []
    for j in range(5):
        m = want[:, j]
        err.append(np.mean(np.abs(p[m, j] - y[m, j])))
        nmse.append(np.mean((p[m, j] - y[m, j]) ** 2) / np.var(y[m, j]))
        corr.append(np.corrcoef(p[m, j], y[m, j])[0, 1] if p[m, j].std() > 1e-9 else 0.0)
    return np.mean(err), np.mean(nmse), np.mean(corr)


if __name__ == "__main__":
    data = {t: with_position(t) for t in SESSIONS}
    e5_cnn.load = lambda t: data[t]
    lines = ["method                    session | error (share of full curl) | NMSE of position | correlation"]
    for test in SESSIONS:
        out = e5_cnn.train_predict(test, "P", **CHOSEN)
        d = data[test]
        p = out["pred"]
        shown = {"rest": np.zeros_like(p), "direct": p, "direct, smoothed": smooth(p, d["take"]),
                 "direct, smoothed, gated": np.where(d["act"], smooth(p, d["take"]), 0.0)}
        for name, q in shown.items():
            e, n, c = score(q, d["P"], d["M"])
            lines.append(f"{name:25s} {test:7s} | {e:6.0%} | {n:5.2f} | {c:5.2f}")
            print(lines[-1], flush=True)
    (HERE / "e8_direct.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
