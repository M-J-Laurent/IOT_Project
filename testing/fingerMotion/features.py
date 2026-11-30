"""Windowed features + labels for the stage-1/2/3 baseline models.

Per window (default 0.5 s, hop 0.1 s) of the 6 IMU channels:
  * log band power in N_BANDS log-spaced bands (2 Hz .. 0.45*fs) for each channel and for acc/gyro summed over axes
  * normalised per recording: the median of that recording's own still windows is subtracted
    ("relative to this user/mount's noise floor" - the cheapest calibration tier).
Labels per window:
  y1  0 = nothing/still, 1 = finger movement, 2 = other motion (hand-only / gesture sets)
  A   (5,) which fingers are moving (from the nominal metronome trajectory, shifted by a reaction lag)
  D   (5,) signed position change over the window (nominal or camera positions)
  P0  (5,) position at the start of the window (the 'previous position' prior)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from dataio import Recording
from labels import FINGERS

N_BANDS = 8
ACTIVE_RANGE = 0.1  # a finger counts as moving if its nominal position changes by more than this inside a window


def band_edges(fs: float) -> np.ndarray:
    return np.geomspace(2.0, 0.45 * fs, N_BANDS + 1)


def feature_names() -> list[str]:
    ch = ["aX", "aY", "aZ", "gX", "gY", "gZ", "acc", "gyr"]
    return [f"{c}_b{b}" for c in ch for b in range(N_BANDS)]


def window_features(seg: np.ndarray, fs: float, edges: np.ndarray) -> np.ndarray:
    """seg: (L, 6) -> (8 * N_BANDS,) log10 band powers."""
    L = len(seg)
    x = (seg - seg.mean(axis=0)) * np.hanning(L)[:, None]
    P = np.abs(np.fft.rfft(x, axis=0)) ** 2 / L
    f = np.fft.rfftfreq(L, 1 / fs)
    bands = np.stack([P[(f >= lo) & (f < hi)].sum(axis=0) for lo, hi in zip(edges[:-1], edges[1:])])  # (nb, 6)
    grouped = np.stack([bands[:, :3].sum(axis=1), bands[:, 3:].sum(axis=1)], axis=1)                    # (nb, 2)
    return np.log10(np.hstack([bands, grouped]).T.ravel() + 1e-12)


def rich_features(seg: np.ndarray) -> np.ndarray:
    """Signed, orientation-aware features for a (L, 6) window of rest-baseline-subtracted data:
    per-channel mean, net change (last third minus first third), std, and the pairwise correlations between the
    three accel axes and between the three gyro axes (which axes move together = the direction of the motion)."""
    L = len(seg)
    third = max(1, L // 3)
    mean = seg.mean(axis=0)
    change = seg[-third:].mean(axis=0) - seg[:third].mean(axis=0)
    std = seg.std(axis=0)
    c = np.corrcoef(seg.T + 1e-9 * np.random.default_rng(0).standard_normal(seg.T.shape))
    corr = [c[0, 1], c[0, 2], c[1, 2], c[3, 4], c[3, 5], c[4, 5]]
    return np.hstack([mean, change, std, corr])


RICH_NAMES = [f"{k}_{c}" for k in ("mean", "change", "std") for c in ("aX", "aY", "aZ", "gX", "gY", "gZ")] + \
             ["corr_aXY", "corr_aXZ", "corr_aYZ", "corr_gXY", "corr_gXZ", "corr_gYZ"]


def shape_features(seg: np.ndarray, base: np.ndarray) -> np.ndarray:
    """16 numbers that do not depend on which way the board's axes point, for accel then gyro: size of the signal minus
    the still baseline (mean, std, max), std of the raw magnitude, size of the net change, total spread (log trace of the
    covariance) and how that spread is divided between the 2nd and 3rd principal axes."""
    L = len(seg)
    third = max(1, L // 3)
    out = []
    for x, b in ((seg[:, :3], base[:3]), (seg[:, 3:], base[3:])):
        mag = np.linalg.norm(x - b, axis=1)
        ev = np.maximum(np.sort(np.linalg.eigvalsh(np.cov(x.T)))[::-1], 1e-12)
        out += [mag.mean(), mag.std(), mag.max(), np.linalg.norm(x, axis=1).std(),
                np.linalg.norm(x[-third:].mean(0) - x[:third].mean(0)), np.log10(ev.sum()), ev[1] / ev.sum(),
                ev[2] / ev.sum()]
    return np.array(out)


@dataclass
class Dataset:
    X: np.ndarray
    y1: np.ndarray
    A: np.ndarray
    D: np.ndarray
    P0: np.ndarray
    rec: np.ndarray      # recording index per window
    tag: np.ndarray      # session tag per window (str)
    subject: np.ndarray
    names: list[str]     # recording names, indexed by `rec`


def build_dataset(recs: list[Recording], win_s: float = 0.5, hop_s: float = 0.1, labels: str = "nominal",
                  lag_s: float = 0.15, anchor: bool = True, rich: bool = False, shape: bool = False) -> Dataset:
    cols: dict[str, list] = {k: [] for k in ("X", "y1", "A", "D", "P0", "rec", "tag", "subject")}
    for k, r in enumerate(recs):
        fs, L, hop = r.fs, int(round(win_s * r.fs)), max(1, int(round(hop_s * r.fs)))
        starts = np.arange(0, len(r.t) - L + 1, hop)
        if len(starts) == 0:
            continue
        edges = band_edges(fs)
        sig = np.hstack([r.acc, r.gyr])
        feats = np.array([window_features(sig[s:s + L], fs, edges) for s in starts])
        base = np.median(sig[r.rest_mask], axis=0) if r.rest_mask.sum() > 10 else sig[:int(fs)].mean(axis=0)
        if rich:  # add signed features computed on the signal with this take's own still baseline removed
            sb = sig - base
            feats = np.hstack([feats, np.array([rich_features(sb[s:s + L]) for s in starts])])
        if shape:
            feats = np.hstack([feats, np.array([shape_features(sig[s:s + L], base) for s in starts])])
        still = np.array([r.rest_mask[s:s + L].all() for s in starts])
        if still.sum() >= 3:
            feats = feats - np.median(feats[still], axis=0)  # (signed features: baseline already removed; this just re-centres)
        else:
            print(f"  note: {r.name}: no still baseline windows, features not normalised")

        nom = r.lagged_nominal(lag_s)
        use_cam = labels == "cam" and r.has_cam
        pos = r.cam_positions(anchor) if use_cam else nom
        intended = np.array([f in r.fingers for f in FINGERS])  # fingers this take was meant to move
        for s, x in zip(starts, feats):
            i1 = s + L - 1
            if use_cam:  # intended finger AND the camera actually saw it move (human timing differs from the beeps)
                active = intended & ((pos[s:i1 + 1].max(axis=0) - pos[s:i1 + 1].min(axis=0)) > ACTIVE_RANGE)
            else:
                active = (nom[s:i1 + 1].max(axis=0) - nom[s:i1 + 1].min(axis=0)) > ACTIVE_RANGE
            in_move = (r.phase[s:s + L] == "MOVE").mean()
            if r.kind in ("hand", "gesture"):
                y1 = 2 if in_move > 0.5 else 0
            else:
                y1 = 1 if active.any() else 0
            cols["X"].append(x)
            cols["y1"].append(y1)
            cols["A"].append(active)
            cols["D"].append(pos[i1] - pos[s])
            cols["P0"].append(pos[s])
            cols["rec"].append(k)
            cols["tag"].append(r.tag)
            cols["subject"].append(r.subject)
    arr = {k: np.array(v) for k, v in cols.items()}
    return Dataset(arr["X"], arr["y1"], arr["A"].astype(int), arr["D"], arr["P0"], arr["rec"], arr["tag"],
                   arr["subject"], [r.name for r in recs])
