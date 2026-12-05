"""The experimental "position" finger mode: a small neural network that estimates how curled each finger is from the raw
0.5 s sensor window (experiments/14_stage3, variant C). Trained with PyTorch there; run here with plain numpy, so the
app needs no PyTorch.  Weights: app/models/curl_<subject>.npz (gitignored like the other models).

Output per finger on a linear scale: 0 = rest, -1 = fully curled, above 0 = straighter than rest.
Know its limits: it tends to show only about 25-40% of the real movement, and it has not been tested live.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.special import erf

LOW, HIGH = -1.0, 0.5


def _gelu(x):
    return 0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))


class CurlNet:
    def __init__(self, path: Path):
        d = np.load(path)
        self.path = Path(path)
        self.scale = d["scale"].astype(np.float32)[:, None]
        self.points = int(d["points"])
        self.nets = [{k.split(".", 1)[1]: d[k].astype(np.float32) for k in d.files if k.startswith(f"s{s}.")}
                     for s in range(int(d["seeds"]))]

    @staticmethod
    def _forward(w: dict, x: np.ndarray) -> np.ndarray:
        for b in range(3):                      # convolution (9 wide), batch norm, GELU, average of every 3 points
            conv = w[f"body.{b}.0.weight"]                                              # (out, in, 9)
            win = np.lib.stride_tricks.sliding_window_view(np.pad(x, ((0, 0), (4, 4))), 9, axis=1)  # (in, length, 9)
            y = conv.reshape(len(conv), -1) @ win.transpose(0, 2, 1).reshape(-1, win.shape[1])
            n = f"body.{b}.1."
            y = (y - w[n + "running_mean"][:, None]) / np.sqrt(w[n + "running_var"][:, None] + 1e-5)
            y = _gelu(y * w[n + "weight"][:, None] + w[n + "bias"][:, None])
            x = y[:, :y.shape[1] // 3 * 3].reshape(len(y), -1, 3).mean(axis=2)
        h = _gelu(w["head.2.weight"] @ x.reshape(-1) + w["head.2.bias"])
        return w["head.4.weight"] @ h + w["head.4.bias"]

    def raw(self, x: np.ndarray) -> np.ndarray:
        """x: (6, points) already resampled, still level removed, not yet scaled."""
        x = (x * self.scale).astype(np.float32)
        return np.mean([self._forward(w, x) for w in self.nets], axis=0)

    def predict(self, window: np.ndarray, still: np.ndarray) -> np.ndarray:
        """window: (n, 6) the last 0.5 s (accel g, gyro deg/s); still: (6,) what the sensor read while still."""
        n = len(window)
        at = np.linspace(0, n - 1, self.points)
        x = np.stack([np.interp(at, np.arange(n), window[:, c] - still[c]) for c in range(6)])
        return np.clip(self.raw(x), LOW, HIGH)
