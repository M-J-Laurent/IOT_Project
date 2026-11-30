"""Neural networks on the GPU for the overnight run (run with experiments/12_overnight/.venv).

Input: the last `hist` seconds of signal ending with each window (causal, so usable live).
Outputs: 5 finger logits, trained on finger windows; with gate=True also a 3-way still/finger/other head, trained on all
windows. Epochs are fixed in advance: nothing is chosen by looking at the test session during training.
"""
from __future__ import annotations

import json
import time

import numpy as np
import torch
from scipy import signal
from torch import nn

from harness import CACHE, RESULTS, WHICH, SESSIONS, combine, raw_takes, session_scores, split_ids

DEV = "cuda" if torch.cuda.is_available() else "cpu"
FS = 432
DEFAULT = dict(arch="conv", hist=1.5, epochs=12, seeds=3, width=1.0, rot=20.0, lr=3e-3, wd=0.02, drop=0.5, pre="hp0.5",
               gate=False, mask=0.0, mixup=0.0, batch=128)


class Data:
    """All takes as one long tensor on the GPU; a window = the N samples before its end index."""

    def __init__(self, takes, cfg):
        self.N = int(round(cfg["hist"] * FS))
        sigs, ends, pos = [], [], 0
        scale = np.r_[np.full(3, 1 / 0.05), np.full(3, 1 / 10.0)]
        for t in takes:
            if cfg["pre"].startswith("hp"):
                sos = signal.butter(2, float(cfg["pre"][2:]), "highpass", fs=t["fs"], output="sos")
                x = signal.sosfilt(sos, t["sig"] - t["sig"][:1], axis=0)
            else:                                  # "still": only the still-start level removed (keeps slow motion)
                x = t["sig"] - np.median(t["sig"][t["rest"]], axis=0)
            sigs.append(np.vstack([np.zeros((self.N, 6)), x * scale]))
            ends.append(pos + self.N + t["starts"] + t["L"])
            pos += len(sigs[-1])
        self.x = torch.tensor(np.vstack(sigs), dtype=torch.float32, device=DEV)
        self.ends = ends
        self.offsets = torch.arange(-self.N, 0, device=DEV)

    def windows(self, end_index: torch.Tensor) -> torch.Tensor:
        return self.x[end_index[:, None] + self.offsets]                # (k, N, 6)


def random_rotations(k, max_deg, gen):
    axis = torch.randn(k, 3, device=DEV, generator=gen)
    axis = axis / axis.norm(dim=1, keepdim=True)
    a = torch.rand(k, device=DEV, generator=gen) * np.radians(max_deg)
    K = torch.zeros(k, 3, 3, device=DEV)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -axis[:, 2], axis[:, 1], -axis[:, 0]
    K = K - K.transpose(1, 2)
    eye = torch.eye(3, device=DEV).expand(k, 3, 3)
    return eye + torch.sin(a)[:, None, None] * K + (1 - torch.cos(a))[:, None, None] * (K @ K)


def augment(x, cfg, gen):
    k = len(x)
    if cfg["rot"] > 0:
        R = random_rotations(k, cfg["rot"], gen)
        x = torch.cat([x[:, :, :3] @ R.transpose(1, 2), x[:, :, 3:] @ R.transpose(1, 2)], dim=2)
    x = x * (0.8 + 0.4 * torch.rand(k, 1, 1, device=DEV, generator=gen))
    x = x + 0.05 * torch.randn(x.shape, device=DEV, generator=gen)
    if cfg["mask"] > 0:                                                  # hide a random stretch of time
        L = x.shape[1]
        width = int(cfg["mask"] * L)
        start = torch.randint(0, L - width, (k,), device=DEV, generator=gen)
        t = torch.arange(L, device=DEV)[None, :]
        x = x * ~((t >= start[:, None]) & (t < start[:, None] + width))[:, :, None]
    return x


def prep(x):
    return torch.asinh(x).transpose(1, 2)                                # (k, 6, N)


class Conv(nn.Module):
    def __init__(self, cfg, n_in):
        super().__init__()
        w = cfg["width"]
        layers, c = [], 6
        for out, ks in ((24, 15), (48, 9), (64, 9), (64, 7)):
            out = int(out * w)
            layers += [nn.Conv1d(c, out, ks, stride=2, padding=ks // 2), nn.BatchNorm1d(out), nn.GELU()]
            c = out
        self.body = nn.Sequential(*layers)
        self.drop = nn.Dropout(cfg["drop"])
        self.fingers = nn.Linear(2 * c, 5)
        self.gate = nn.Linear(2 * c, 3)

    def forward(self, x):
        z = self.body(x)
        z = self.drop(torch.cat([z.mean(-1), z.amax(-1)], dim=1))
        return self.fingers(z), self.gate(z)


class Spatial(nn.Module):
    """Time filters per axis, then mixing of the axes, then power: a learned version of the covariance features."""

    def __init__(self, cfg, n_in):
        super().__init__()
        ft, fm = int(16 * cfg["width"]), int(32 * cfg["width"])
        self.time = nn.Conv2d(1, ft, (1, 33), padding=(0, 16), bias=False)
        self.mix = nn.Conv2d(ft, fm, (6, 1), bias=False)
        self.norm = nn.BatchNorm2d(fm)
        self.pool = nn.AvgPool2d((1, 108), stride=(1, 54))
        n_pool = (n_in - 108) // 54 + 1
        self.drop = nn.Dropout(cfg["drop"])
        self.fingers = nn.Linear(fm * n_pool, 5)
        self.gate = nn.Linear(fm * n_pool, 3)

    def forward(self, x):
        z = self.norm(self.mix(self.time(x.unsqueeze(1))))
        z = self.drop(torch.log(self.pool(z * z) + 1e-4).flatten(1))
        return self.fingers(z), self.gate(z)


class Res(nn.Module):
    """Deeper residual network with dilations (a small TCN)."""

    def __init__(self, cfg, n_in):
        super().__init__()
        c = int(48 * cfg["width"])
        self.stem = nn.Sequential(nn.Conv1d(6, c, 15, stride=4, padding=7), nn.BatchNorm1d(c), nn.GELU())
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.Conv1d(c, c, 5, padding=2 * d, dilation=d), nn.BatchNorm1d(c), nn.GELU(), nn.Dropout(0.2),
                          nn.Conv1d(c, c, 1), nn.BatchNorm1d(c)) for d in (1, 2, 4, 8))
        self.drop = nn.Dropout(cfg["drop"])
        self.fingers = nn.Linear(2 * c, 5)
        self.gate = nn.Linear(2 * c, 3)

    def forward(self, x):
        z = self.stem(x)
        for b in self.blocks:
            z = torch.relu(z + b(z))
        z = self.drop(torch.cat([z.mean(-1), z.amax(-1)], dim=1))
        return self.fingers(z), self.gate(z)


ARCH = {"conv": Conv, "spatial": Spatial, "res": Res}


def train(cfg, data, takes, train_ids, seed):
    torch.manual_seed(seed)
    gen = torch.Generator(device=DEV).manual_seed(seed)
    ends = torch.tensor(np.concatenate([data.ends[i] for i in train_ids]), device=DEV)
    y1 = torch.tensor(np.concatenate([takes[i]["y1"] for i in train_ids]), device=DEV, dtype=torch.long)
    A = torch.tensor(np.concatenate([takes[i]["A"] for i in train_ids]), device=DEV, dtype=torch.float32)
    pool = torch.arange(len(ends), device=DEV) if cfg["gate"] else torch.nonzero(y1 == 1).flatten()
    n_fin = int((y1 == 1).sum())
    steps_per_epoch = max(1, n_fin // cfg["batch"])                     # same number of updates with or without gate
    net = ARCH[cfg["arch"]](cfg, data.N).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg["lr"], total_steps=cfg["epochs"] * steps_per_epoch)
    bce, ce = nn.BCEWithLogitsLoss(reduction="none"), nn.CrossEntropyLoss()
    net.train()
    for _ in range(cfg["epochs"] * steps_per_epoch):
        pick = pool[torch.randint(0, len(pool), (cfg["batch"],), device=DEV, generator=gen)]
        x = augment(data.windows(ends[pick]), cfg, gen)
        target, state = A[pick], y1[pick]
        lam = None
        if cfg["mixup"] > 0:
            lam = float(np.random.default_rng(int(torch.randint(1 << 30, (1,), generator=gen, device=DEV))).beta(cfg["mixup"], cfg["mixup"]))
            perm = torch.randperm(len(x), device=DEV, generator=gen)
            x = lam * x + (1 - lam) * x[perm]
        logits, gate = net(prep(x))
        is_f = (state == 1).float()[:, None]
        if lam is None:
            loss = (bce(logits, target) * is_f).sum() / (5 * is_f.sum().clamp(min=1))
            if cfg["gate"]:
                loss = loss + ce(gate, state)
        else:
            f2 = (state[perm] == 1).float()[:, None]
            loss = (lam * (bce(logits, target) * is_f).sum() + (1 - lam) * (bce(logits, target[perm]) * f2).sum()) / \
                   (5 * (lam * is_f.sum() + (1 - lam) * f2.sum()).clamp(min=1))
            if cfg["gate"]:
                loss = loss + lam * ce(gate, state) + (1 - lam) * ce(gate, state[perm])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    net.eval()
    return net


@torch.no_grad()
def predict(net, data, takes, test_ids):
    ends = torch.tensor(np.concatenate([data.ends[i][takes[i]["late"]] for i in test_ids]), device=DEV)
    pf, p1 = [], []
    for k in range(0, len(ends), 1024):
        logits, gate = net(prep(data.windows(ends[k:k + 1024])))
        pf.append(torch.sigmoid(logits))
        p1.append(torch.softmax(gate, dim=1))
    return torch.cat(p1).cpu().numpy(), torch.cat(pf).cpu().numpy()


def base_predictions(tag):
    """Stage-1 and finger probabilities of the best non-neural model (made by cnn.py / make_base.py)."""
    z = np.load(CACHE / f"base_pred_{tag}.npz")
    return z["p1"], z["pf"]


def run(name, note="", sessions=WHICH, **overrides):
    """Train per held-out session, score the network alone and blended with the non-neural model."""
    cfg = {**DEFAULT, **overrides}
    takes = raw_takes()
    data = Data(takes, cfg)
    t0 = time.time()
    alone, blend, own_gate = {}, {}, {}
    for tag in sessions:
        tr, te = split_ids(takes, tag)
        preds = [predict(train(cfg, data, takes, tr, s), data, takes, te) for s in range(cfg["seeds"])]
        p1_net = np.mean([p[0] for p in preds], axis=0)
        pf_net = np.mean([p[1] for p in preds], axis=0)
        np.savez(CACHE / f"net_{name.replace(' ', '_')}_{tag}.npz", p1=p1_net, pf=pf_net)
        p1_base, pf_base = base_predictions(tag)
        alone[tag] = session_scores(takes, te, p1_base, pf_net)
        blend[tag] = session_scores(takes, te, p1_base, (pf_net + pf_base) / 2)
        if cfg["gate"]:
            own_gate[tag] = session_scores(takes, te, p1_net, pf_net)
    keys = ("top1", "top1_onset", "take_top1", "f1", "exact")
    rows = {}
    for label, per in ((name, alone), (f"{name} | blend", blend), (f"{name} | own gate", own_gate)):
        if not per:
            continue
        m = {k: float(np.nanmean([per[t][k] for t in per])) for k in keys}
        m["per_session_top1"] = {t: round(per[t]["top1"], 3) for t in per}
        for k in ("hand", "still"):
            n, d = (sum(per[t]["counts"][k][i] for t in per) for i in (0, 1))
            m[f"{k}_fp"] = n / d if d else float("nan")
        tp, fp, fn = (sum(per[t]["counts"]["moved"][i] for t in per) for i in range(3))
        m["moved_f1"] = 2 * tp / max(1, 2 * tp + fp + fn)
        rows[label] = m
        print(f"{label[:46]:46s} top1 {m['top1']:.3f} onset {m['top1_onset']:.3f} take {m['take_top1']:.2f} "
              f"f1 {m['f1']:.3f} exact {m['exact']:.2f} moved {m['moved_f1']:.2f} hand {m['hand_fp']:.2f} "
              f"still {m['still_fp']:.2f}  {m['per_session_top1']}  [{time.time() - t0:.0f}s]", flush=True)
        with RESULTS.open("a", encoding="utf-8") as f:
            f.write(json.dumps(dict(name=label, cfg=cfg, note=note, metrics=m, when=time.strftime("%H:%M"))) + "\n")
    return rows
