"""E11: small neural networks that read the raw signal, for the "which finger" stage. Run with .venv here (PyTorch).

Input: the 1.5 s of signal that ends with each window (causal, so usable live), high-passed at 0.5 Hz. Two designs:
  conv     a small 1-D convolutional network
  spatial  filters in time, then mixes the 6 axes, squares and averages: learns band-limited between-axis power,
           the learned version of the covariance features that helped
Training augmentation: random rotation of the board (<= 20 deg), amplitude 0.8-1.2, small noise. Epochs are FIXED in
advance (no early stopping on test data). Stage 1 ("is it a finger") is always the current extra-trees model.

  .venv\\Scripts\\python cnn.py [epochs] [seeds]
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import torch
from scipy import signal
from torch import nn

from harness import CACHE, CURRENT, RESULTS, WHICH, fit_predict, raw_takes, rotation, session_scores, split_ids

HIST_S, N = 1.5, 648
SCALE = np.r_[np.full(3, 1 / 0.05), np.full(3, 1 / 10.0)].astype(np.float32)
torch.set_num_threads(8)


def prepared(takes):
    """Per take: the high-passed, scaled signal (padded at the front) and each window's end index into it."""
    out = []
    for t in takes:
        sos = signal.butter(2, 0.5, "highpass", fs=t["fs"], output="sos")
        h = signal.sosfilt(sos, t["sig"] - t["sig"][:1], axis=0).astype(np.float32) * SCALE
        pad = np.zeros((N, 6), np.float32)
        out.append((np.vstack([pad, h]), t["starts"] + t["L"] + N))
    return out


def batch(data, index, rng=None):
    """index: (k, 2) rows of (take, window end). Returns (k, 6, N)."""
    x = np.stack([data[i][0][e - N:e] for i, e in index])
    if rng is not None:
        k = len(x)
        R = np.stack([rotation(int(s), float(d)) for s, d in zip(rng.integers(1 << 30, size=k), rng.uniform(0, 20, k))])
        R = R.astype(np.float32)
        x = np.concatenate([np.einsum("knc,kdc->knd", x[:, :, :3], R), np.einsum("knc,kdc->knd", x[:, :, 3:], R)], axis=2)
        x = x * rng.uniform(0.8, 1.2, (k, 1, 1)).astype(np.float32) + rng.normal(0, 0.05, x.shape).astype(np.float32)
    return torch.from_numpy(np.arcsinh(x).transpose(0, 2, 1).copy())


class Conv(nn.Module):
    def __init__(self):
        super().__init__()
        layers, c = [], 6
        for out, k in ((24, 15), (48, 9), (64, 9), (64, 7)):
            layers += [nn.Conv1d(c, out, k, stride=2, padding=k // 2), nn.BatchNorm1d(out), nn.GELU()]
            c = out
        self.body = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Dropout(0.5), nn.Linear(128, 5))

    def forward(self, x):
        z = self.body(x)
        return self.head(torch.cat([z.mean(-1), z.amax(-1)], dim=1))


class Spatial(nn.Module):
    def __init__(self, f_time=16, f_mix=32):
        super().__init__()
        self.time = nn.Conv2d(1, f_time, (1, 33), padding=(0, 16), bias=False)      # filters in time, per axis
        self.mix = nn.Conv2d(f_time, f_mix, (6, 1), bias=False)                     # mix the 6 axes
        self.norm = nn.BatchNorm2d(f_mix)
        self.pool = nn.AvgPool2d((1, 108), stride=(1, 54))
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.5), nn.Linear(f_mix * 11, 5))

    def forward(self, x):
        z = self.norm(self.mix(self.time(x.unsqueeze(1))))
        return self.head(torch.log(self.pool(z * z) + 1e-4))


def train_net(make, data, takes, train_ids, epochs, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    index = np.array([(i, data[i][1][w]) for i in train_ids for w in np.flatnonzero(takes[i]["y1"] == 1)])
    target = np.concatenate([takes[i]["A"][takes[i]["y1"] == 1] for i in train_ids]).astype(np.float32)
    net = make()
    steps = epochs * (len(index) // 128)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps)
    loss_fn = nn.BCEWithLogitsLoss()
    net.train()
    for _ in range(epochs):
        order = rng.permutation(len(index))
        for b in range(len(index) // 128):
            pick = order[b * 128:(b + 1) * 128]
            opt.zero_grad()
            loss = loss_fn(net(batch(data, index[pick], rng)), torch.from_numpy(target[pick]))
            loss.backward()
            opt.step()
            sched.step()
    net.eval()
    return net


def predict(net, data, takes, test_ids):
    index = np.array([(i, data[i][1][w]) for i in test_ids for w in np.flatnonzero(takes[i]["late"])])
    with torch.no_grad():
        return np.concatenate([torch.sigmoid(net(batch(data, index[k:k + 512]))).numpy()
                               for k in range(0, len(index), 512)])


def main():
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    takes = raw_takes()
    data = prepared(takes)
    new = dict(features=("shape", "cov_h1.5", "covlag_h1.5"), gate_features=CURRENT, model=["et:100,5,sqrt", "logreg:0.003"])
    base = {}
    for tag in WHICH:                                 # the best non-neural model on the same splits, kept for blending
        cache = CACHE / f"base_pred_{tag}.npz"
        if cache.exists():
            z = np.load(cache)
            base[tag] = (z["p1"], z["pf"])
        else:
            tr, te = split_ids(takes, tag)
            base[tag] = fit_predict(new, takes, tr, te, "clean")
            np.savez(cache, p1=base[tag][0], pf=base[tag][1])
        print("baseline predictions", tag, flush=True)
    for name, make in (("spatial", Spatial), ("conv", Conv)):
        per = {k: {} for k in (name, f"blend: new + {name}")}
        for tag in WHICH:
            tr, te = split_ids(takes, tag)
            t0 = time.time()
            pf = np.mean([predict(train_net(make, data, takes, tr, epochs, s), data, takes, te) for s in range(seeds)], axis=0)
            np.save(CACHE / f"cnn_{name}_{tag}.npy", pf)
            p1, pf_base = base[tag]
            per[name][tag] = session_scores(takes, te, p1, pf)
            per[f"blend: new + {name}"][tag] = session_scores(takes, te, p1, (pf + 2 * pf_base) / 3)
            print(f"  {name} {tag}: top1 {per[name][tag]['top1']:.3f}  blend {per[f'blend: new + {name}'][tag]['top1']:.3f}"
                  f"  ({time.time() - t0:.0f} s)", flush=True)
        for label, p in per.items():
            avg = {k: float(np.nanmean([p[t][k] for t in WHICH])) for k in ("top1", "top1_onset", "take_top1", "f1", "exact")}
            per_s = {t: round(p[t]["top1"], 3) for t in WHICH}
            print(f"{label:26s} top1 {avg['top1']:.3f} onset {avg['top1_onset']:.3f} take {avg['take_top1']:.2f} "
                  f"f1 {avg['f1']:.3f} exact {avg['exact']:.2f}  {per_s}", flush=True)
            with RESULTS.open("a", encoding="utf-8") as f:
                f.write(json.dumps(dict(name=f"{label} ({epochs} epochs, {seeds} seeds)", note="E11 neural nets",
                                        metrics={**avg, "per_session_top1": per_s})) + "\n")


if __name__ == "__main__":
    main()
