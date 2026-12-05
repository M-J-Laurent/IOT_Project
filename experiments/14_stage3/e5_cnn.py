"""E5: small neural networks on the raw 0.5 s window (6 signals x 216 points), all five fingers at once.
Same answers (T2, as recorded) and same folds as E4. Settings fixed in advance; no search over epochs on the test.
Run with the PyTorch environment:  experiments/12_overnight/.venv/Scripts/python.exe experiments/14_stage3/e5_cnn.py
"""
from __future__ import annotations

import sys

import numpy as np
import torch
from torch import nn

from common import HERE, SESSIONS
from lib import load, report

DEV = "cuda" if torch.cuda.is_available() else "cpu"
SCALE = np.r_[np.full(3, 8.0), np.full(3, 0.05)][None, :, None]       # g and deg/s to similar sizes


class Net(nn.Module):
    def __init__(self, width=32, extra=0):
        super().__init__()

        def block(i, o):
            return nn.Sequential(nn.Conv1d(i, o, 9, padding=4, bias=False), nn.BatchNorm1d(o), nn.GELU(), nn.AvgPool1d(3))

        self.body = nn.Sequential(block(6, width), block(width, width * 2), block(width * 2, width * 2))
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(width * 2 * 8, 96), nn.GELU(),
                                  nn.Linear(96, 5))

    def forward(self, x):
        return self.head(self.body(x))


def train_predict(test: str, target: str, epochs: int, width: int, augment: bool, seeds: int = 3) -> dict:
    train = [load(t) for t in SESSIONS if t != test]
    te = load(test)
    X = torch.tensor(np.vstack([d["raw"] for d in train]) * SCALE, dtype=torch.float32, device=DEV)
    Y = torch.tensor(np.vstack([d[target] for d in train]), dtype=torch.float32, device=DEV)
    M = torch.tensor(np.vstack([d["M"] for d in train]), dtype=torch.float32, device=DEV)
    keep = M.any(dim=1)
    X, Y, M = X[keep], Y[keep], M[keep]
    var = ((Y ** 2) * M).sum(0) / M.sum(0)
    Xte = torch.tensor(te["raw"] * SCALE, dtype=torch.float32, device=DEV)
    preds = []
    for seed in range(seeds):
        torch.manual_seed(seed)
        net = Net(width).to(DEV)
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=0.05)
        steps = len(X) // 128
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=epochs * steps)
        net.train()
        for _ in range(epochs):
            order = torch.randperm(len(X), device=DEV)
            for b in range(steps):
                i = order[b * 128:(b + 1) * 128]
                x = X[i]
                if augment:                           # a slightly turned and differently strapped board
                    q, _ = torch.linalg.qr(torch.eye(3, device=DEV) + 0.2 * torch.randn(len(i), 3, 3, device=DEV))
                    q = q * torch.sign(torch.diagonal(q, dim1=1, dim2=2)).unsqueeze(1)
                    x = torch.cat([q @ x[:, :3], q @ x[:, 3:]], dim=1)
                    x = x * (1 + 0.2 * (torch.rand(len(i), 1, 1, device=DEV) - 0.5))
                loss = ((((net(x) - Y[i]) ** 2) / var) * M[i]).sum() / M[i].sum()
                opt.zero_grad()
                loss.backward()
                opt.step()
                sch.step()
        net.eval()
        with torch.no_grad():
            preds.append(net(Xte).cpu().numpy())
    return dict(pred=np.mean(preds, axis=0), y=te[target], M=te["M"])


if __name__ == "__main__":
    folds = sys.argv[1:] or ["main", "day2"]
    for name, kw in (("cnn 20 epochs", dict(epochs=20, width=32, augment=False)),
                     ("cnn 20 epochs, rotated copies", dict(epochs=20, width=32, augment=True)),
                     ("cnn 40 epochs, rotated copies", dict(epochs=40, width=32, augment=True)),
                     ("cnn narrow 20 epochs, rotated copies", dict(epochs=20, width=16, augment=True))):
        parts = {t: train_predict(t, "T2", **kw) for t in folds}
        report(f"E5 choose {name}", parts)
        (HERE / "cache").mkdir(exist_ok=True)
        for t, p in parts.items():                    # kept for the combinations in E6
            np.save(HERE / "cache" / ("pred_" + name.replace(" ", "_").replace(",", "") + f"_{t}.npy"), p["pred"])
