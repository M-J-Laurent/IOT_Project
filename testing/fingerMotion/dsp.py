"""Causal filtering, event detector (lab06 pipeline, generalised) and spectral helpers."""
from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import product

import numpy as np
from scipy import signal

from dataio import SETTLE_S, Recording


# ----------------------------------------------------------------------------- filtering / energy
def causal_bandpass(x: np.ndarray, fs: float, lo: float, hi: float, order: int = 2) -> np.ndarray:
    hi = min(hi, 0.45 * fs)
    if lo <= 0:
        sos = signal.butter(order, hi, "lowpass", fs=fs, output="sos")
    else:
        sos = signal.butter(order, [lo, hi], "bandpass", fs=fs, output="sos")
    return signal.sosfilt(sos, x, axis=0)


def despike(x: np.ndarray) -> np.ndarray:
    """Causal 3-sample median: removes single-sample outliers."""
    return np.median([x, np.vstack([x[:1], x[:-1]]), np.vstack([x[:2], x[:-2]])], axis=0)


def band_energy(x: np.ndarray, fs: float, band: tuple[float, float], tau_s: float = 0.05) -> np.ndarray:
    """Exponential moving average (time constant tau_s) of the squared band-passed signal, summed over axes."""
    y = causal_bandpass(despike(x), fs, *band)
    a = 1 - np.exp(-1 / (fs * tau_s))
    return signal.lfilter([a], [1, a - 1], (y ** 2).sum(axis=1))


def hysteresis(e: np.ndarray, hi: float, lo: float, on_n: int, off_n: int) -> np.ndarray:
    on, up, down, out = False, 0, 0, np.zeros(len(e), bool)
    for i, v in enumerate(e):
        up = up + 1 if v > hi else 0
        down = down + 1 if v < lo else 0
        on = (up >= on_n) if not on else (down < off_n)
        out[i] = on
    return out


# ----------------------------------------------------------------------------- detector
@dataclass(frozen=True)
class DetCfg:
    acc_band: tuple = (2.0, 20.0)
    gyr_band: tuple = (2.0, 20.0)
    hi: float = 8.0      # start threshold, in multiples of the still-baseline energy
    lo: float = 3.0      # release threshold
    on_s: float = 0.03   # must stay above `hi` this long to start
    off_s: float = 0.10  # must stay below `lo` this long to stop
    tau_s: float = 0.05  # energy smoothing
    fuse: str = "max"    # max | acc | gyr


def run_detector(rec: Recording, cfg: DetCfg = DetCfg()) -> tuple[np.ndarray, np.ndarray]:
    """Returns (fused energy ratio vs the recording's own still baseline, boolean 'event active')."""
    rest = rec.rest_mask
    ratios = {}
    for name, x, band in (("acc", rec.acc, cfg.acc_band), ("gyr", rec.gyr, cfg.gyr_band)):
        e = band_energy(x - np.median(x[rest], axis=0), rec.fs, band, cfg.tau_s)
        ratios[name] = e / max(e[rest].mean(), 1e-30)
    fused = np.maximum(ratios["acc"], ratios["gyr"]) if cfg.fuse == "max" else ratios[cfg.fuse]
    on = hysteresis(fused, cfg.hi, cfg.lo, max(1, round(cfg.on_s * rec.fs)), max(1, round(cfg.off_s * rec.fs)))
    return fused, on


def _dilate(mask: np.ndarray, fs: float, seconds: float) -> np.ndarray:
    from scipy.ndimage import binary_dilation

    return binary_dilation(mask, iterations=max(1, int(round(seconds * fs))))


def score_detection(rec: Recording, on: np.ndarray, tol: float = 0.3, gt: str = "auto") -> dict:
    """Detector vs ground truth of when motion really happens.

    gt="cam": the camera sees a finger moving (human timing deviates from the beeps by up to ~1 s, so this is the
    better truth); gt="cue": the metronome movement period. "auto" uses the camera when the recording has one.
      recall       share of truly-moving time flagged (counting a hit within +-0.15 s)
      false_alarm  share of time farther than `tol` from any true motion that is flagged
      onset_s      first detection minus first true motion (negative = early)"""
    settled = rec.t - rec.t[0] > SETTLE_S
    use_cam = (gt == "cam" or (gt == "auto" and rec.has_cam)) and rec.kind in ("finger", "finger+hand", "rest")
    if use_cam:
        from scipy.ndimage import binary_opening

        # drop camera blips shorter than ~0.2 s so a tracking glitch isn't treated as the start of motion
        truth = binary_opening(rec.cam_moving().any(axis=1), structure=np.ones(max(1, int(0.2 * rec.fs)))) & settled
    elif rec.kind == "rest":
        truth = np.zeros(len(rec.t), bool)
    else:
        truth = (rec.rel >= 0) & (rec.rel <= rec.move_dur)
    far = settled & ~_dilate(truth, rec.fs, tol)
    hit = _dilate(on, rec.fs, 0.15)
    onset = np.nan
    if truth.any():
        # the camera-motion mask comes from a centred 0.5 s window, so it flags motion ~0.25 s early
        t0 = rec.t[np.argmax(truth)] + (0.25 if use_cam else 0.0)
        edges = np.where(np.diff(np.r_[0, (on & settled).astype(int)]) == 1)[0]
        later = [rec.t[i] for i in edges if rec.t[i] >= t0 - tol]
        onset = later[0] - t0 if later else np.nan
    n_edges = int((np.diff(np.r_[0, (on & settled).astype(int)]) == 1).sum())
    return dict(recall=float(hit[truth].mean()) if truth.any() else np.nan,
                false_alarm=float(on[far].mean()) if far.any() else np.nan,
                onset_s=float(onset), events=n_edges, truth="cam" if use_cam else "cue")


def sweep(recs: list[Recording], base: DetCfg = DetCfg()) -> list[tuple[float, DetCfg, dict]]:
    """Grid search detector settings. Score = recall - 3 * false_alarm (averaged over recordings)."""
    results = []
    for lo_f, hi_f, thr in product((0.5, 1.0, 2.0, 4.0), (10.0, 20.0, 30.0, 45.0), (4.0, 8.0, 16.0)):
        if lo_f >= hi_f:
            continue
        cfg = replace(base, acc_band=(lo_f, hi_f), gyr_band=(lo_f, hi_f), hi=thr, lo=thr * 0.4)
        sc = [score_detection(r, run_detector(r, cfg)[1]) for r in recs]
        rec_m = np.nanmean([s["recall"] for s in sc])
        fa_m = np.nanmean([s["false_alarm"] for s in sc])
        results.append((rec_m - 3 * fa_m, cfg, dict(recall=rec_m, false_alarm=fa_m,
                                                     onset_s=np.nanmedian([s["onset_s"] for s in sc]))))
    return sorted(results, key=lambda r: -r[0])


# ----------------------------------------------------------------------------- spectra
def psd(x: np.ndarray, fs: float, nperseg: int) -> tuple[np.ndarray, np.ndarray]:
    """Welch PSD of (n, 3) data, summed over axes."""
    f, p = signal.welch(signal.detrend(x, axis=0), fs=fs, nperseg=nperseg, axis=0)
    return f, p.sum(axis=1)
