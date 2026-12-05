"""E9: direct position for ALL FIVE fingers, so the fingers that shouldn't move stay put. PyTorch environment.

Training variants (same network and settings as E6/E8, fixed beforehand):
  A  E8 as it was: learns only from the fingers each take was meant to move
  B  all five: the other fingers' answer is "at rest"
  C  B + still and hand-only takes of the training sessions (all five at rest)
  D  all five with the camera's own answer for every finger, + still / hand-only takes at rest
Reference for scoring: intended fingers = camera position; every other finger = at rest.
Shown two ways: "alone" (the network's output for all fingers) and "gated" (only fingers stage 2 picks), 0.3 s average.
Choose on the main and day2 folds; day3 is the check.
"""
from __future__ import annotations

import sys

import numpy as np
import torch

import e5_cnn
from common import HERE, SESSIONS
from e8_direct import smooth, with_position

QUIET_TRAIN = ("main", "day2", "day4", "day5")


def train_predict(train: list[dict], tests: list[dict], seeds: int = 3, keep: list | None = None) -> list[np.ndarray]:
    """train items: raw, P (answers), M (which answers count). Same loop as e5_cnn, all fingers."""
    dev = e5_cnn.DEV
    X = torch.tensor(np.vstack([d["raw"] for d in train]) * e5_cnn.SCALE, dtype=torch.float32, device=dev)
    Y = torch.tensor(np.vstack([d["P"] for d in train]), dtype=torch.float32, device=dev)
    M = torch.tensor(np.vstack([d["M"] for d in train]), dtype=torch.float32, device=dev)
    var = ((Y ** 2) * M).sum(0) / M.sum(0)
    outs = [[] for _ in tests]
    for seed in range(seeds):
        torch.manual_seed(seed)
        net = e5_cnn.Net(32).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=0.05)
        steps, epochs = len(X) // 128, 20
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=epochs * steps)
        net.train()
        for _ in range(epochs):
            order = torch.randperm(len(X), device=dev)
            for b in range(steps):
                i = order[b * 128:(b + 1) * 128]
                q, _ = torch.linalg.qr(torch.eye(3, device=dev) + 0.2 * torch.randn(len(i), 3, 3, device=dev))
                q = q * torch.sign(torch.diagonal(q, dim1=1, dim2=2)).unsqueeze(1)
                x = torch.cat([q @ X[i][:, :3], q @ X[i][:, 3:]], dim=1)
                x = x * (1 + 0.2 * (torch.rand(len(i), 1, 1, device=dev) - 0.5))
                loss = ((((net(x) - Y[i]) ** 2) / var) * M[i]).sum() / M[i].sum()
                opt.zero_grad()
                loss.backward()
                opt.step()
                sch.step()
        net.eval()
        if keep is not None:
            keep.append(net)
        with torch.no_grad():
            for k, d in enumerate(tests):
                x = torch.tensor(d["raw"] * e5_cnn.SCALE, dtype=torch.float32, device=dev)
                outs[k].append(net(x).cpu().numpy())
    return [np.mean(o, axis=0) for o in outs]


def quiet(tag):
    d = dict(np.load(HERE / "cache" / f"quiet_{tag}.npz"))
    d["P"] = np.zeros((len(d["raw"]), 5), np.float32)
    d["M"] = np.ones((len(d["raw"]), 5), bool)
    return d


def variant(name, d):
    want = d["M"]                                                     # intended fingers, from with_position
    if name == "A":
        return d
    answers = d["P"] if name == "D" else np.where(want, d["P"], 0.0).astype(np.float32)
    return dict(d, P=answers, M=np.ones_like(want))


def score(p, d):
    """all: NMSE over the five fingers against the reference; intended: same, only on intended fingers;
    others: how far the other fingers are shown from rest, on average (share of a full curl)."""
    want = d["M"]
    ref = np.where(want, d["P"], 0.0)
    all_, intended = [], []
    for j in range(5):
        var = np.var(ref[:, j])
        all_.append(np.mean((p[:, j] - ref[:, j]) ** 2) / var)
        m = want[:, j]
        intended.append(np.mean((p[m, j] - ref[m, j]) ** 2) / np.var(ref[m, j]))
    return float(np.mean(all_)), float(np.mean(intended)), float(np.mean(np.abs(p[~want])))


if __name__ == "__main__":
    data = {t: with_position(t) for t in SESSIONS}
    lines = ["variant shown  session | NMSE all five | NMSE intended | others off rest | hand-only/still: off rest"]
    for test in (sys.argv[1:] or SESSIONS):
        te = data[test]
        hand = quiet(test) if test != "day3" else None
        rest = np.zeros_like(te["P"])
        a, i, o = score(rest, te)
        lines.append(f"never  move   {test:7s} | {a:5.2f} | {i:5.2f} | {o:5.1%} |  0.0%")
        print(lines[-1], flush=True)
        for name in "ABCD":
            train = [variant(name, data[t]) for t in SESSIONS if t != test]
            if name in "CD":
                train += [quiet(t) for t in QUIET_TRAIN if t != test]
            tests = [te] + ([hand] if hand else [])
            preds = train_predict(train, tests)
            for shown in ("alone", "gated"):
                def view(p, d):
                    p = smooth(np.clip(p, -1.0, 0.5), d["take"])
                    return np.where(d["act"], p, 0.0) if shown == "gated" else p

                a, i, o = score(view(preds[0], te), te)
                h = f"{np.mean(np.abs(view(preds[1], hand))):5.1%}" if hand else "    -"
                lines.append(f"{name:6s} {shown:6s} {test:7s} | {a:5.2f} | {i:5.2f} | {o:5.1%} | {h}")
                print(lines[-1], flush=True)
    (HERE / "e9_all_fingers.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
