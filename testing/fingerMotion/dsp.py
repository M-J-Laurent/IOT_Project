"""Causal filtering, event detector (lab06 pipeline, generalised) and spectral helpers."""
from __future__ import annotations

import warnings
from dataclasses import dataclass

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


def motion_truth(rec: Recording, gt: str = "auto") -> tuple[np.ndarray, str]:
    """When a FINGER really moves (all False for a still take), and where that came from ("cam" or "cue")."""
    key = f"_truth_{gt}"
    if not hasattr(rec, key):
        use_cam = (gt == "cam" or (gt == "auto" and rec.has_cam)) and rec.kind in ("finger", "finger+hand", "rest")
        if use_cam:
            from scipy.ndimage import binary_opening

            # drop camera blips shorter than ~0.2 s so a tracking glitch isn't treated as the start of motion
            truth = binary_opening(rec.cam_moving().any(axis=1), structure=np.ones(max(1, int(0.2 * rec.fs))))
            truth &= rec.t - rec.t[0] > SETTLE_S
        elif rec.kind == "rest":
            truth = np.zeros(len(rec.t), bool)
        else:
            truth = (rec.rel >= 0) & (rec.rel <= rec.move_dur)
        setattr(rec, key, (truth, "cam" if use_cam else "cue"))
    return getattr(rec, key)


def score_detection(rec: Recording, on: np.ndarray, tol: float = 0.3, gt: str = "auto") -> dict:
    """Detector vs ground truth of when a finger really moves.

    gt="cam": the camera sees a finger moving (human timing deviates from the beeps by up to ~1 s, so this is the
    better truth); gt="cue": the metronome movement period. "auto" uses the camera when the recording has one.
      recall       share of truly-moving time flagged. Measured on the same unpadded output as the false alarm: it
                   used to count anything within +-0.15 s of a detection as a hit, and the settings search exploited
                   that with a flickering detector (experiments/03_detector_search)
      false_alarm  share of time farther than `tol` from any true motion that is flagged
      onset_s      first detection minus first true motion (negative = early)
      false_events detections that START farther than `tol` from any true motion, over far_s seconds of such time
      other_fire   hand-only and gesture takes ONLY: share of the movement period flagged. They get no recall or
                   false alarm: hand motion is not a finger movement, and gestures have no finger-level truth."""
    settled = rec.t - rec.t[0] > SETTLE_S
    starts = np.diff(np.r_[0, (on & settled).astype(int)]) == 1
    nan = float("nan")
    out = dict(recall=nan, false_alarm=nan, onset_s=nan, other_fire=nan, false_events=0, far_s=0.0,
               events=int(starts.sum()), truth="cue")
    if rec.kind in ("hand", "gesture"):
        out["other_fire"] = float(on[(rec.rel >= 0) & (rec.rel <= rec.move_dur)].mean())
        return out
    truth, out["truth"] = motion_truth(rec, gt)
    far = settled & ~_dilate(truth, rec.fs, tol) if truth.any() else settled
    if truth.any():
        out["recall"] = float(on[truth].mean())
        # the camera-motion mask comes from a centred 0.5 s window, so it flags motion ~0.25 s early
        t0 = rec.t[np.argmax(truth)] + (0.25 if out["truth"] == "cam" else 0.0)
        i0 = min(int(np.searchsorted(rec.t, t0)), len(on) - 1)
        edges = np.flatnonzero(starts)
        if on[i0] and np.any(edges <= i0):      # already on at the true start: that event's own start (early)
            out["onset_s"] = float(rec.t[edges[edges <= i0][-1]] - t0)
        elif np.any(edges > i0):
            out["onset_s"] = float(rec.t[edges[edges > i0][0]] - t0)
    if far.any():
        out["false_alarm"] = float(on[far].mean())
    out["false_events"] = int((starts & far).sum())
    out["far_s"] = float(far.sum() / rec.fs)
    return out


def summarize(recs: list[Recording], scores: list[dict]) -> dict:
    """Averages per group of takes, kept apart because "firing" means something different in each."""
    def pick(key, *kinds):
        v = [s[key] for r, s in zip(recs, scores) if r.kind in kinds and not np.isnan(s[key])]
        return float(np.mean(v)) if v else float("nan")

    quiet = [s for r, s in zip(recs, scores) if r.kind in ("finger", "rest")]
    far_min = sum(s["far_s"] for s in quiet) / 60
    onsets = [s["onset_s"] for r, s in zip(recs, scores) if r.kind == "finger" and not np.isnan(s["onset_s"])]
    return dict(
        recall=pick("recall", "finger"),                        # finger takes, hand held still
        false_alarm=pick("false_alarm", "finger", "rest"),      # same takes + the still take
        false_per_min=sum(s["false_events"] for s in quiet) / far_min if far_min else float("nan"),
        onset_s=float(np.median(onsets)) if onsets else float("nan"),
        moving_recall=pick("recall", "finger+hand"),            # fingers while the hand also moves
        moving_false_alarm=pick("false_alarm", "finger+hand"),
        hand_fire=pick("other_fire", "hand"),                   # hand moves, fingers don't: should ideally be 0
        gesture_fire=pick("other_fire", "gesture"),
    )


def evaluate(recs: list[Recording], cfg: DetCfg) -> dict:
    return summarize(recs, [score_detection(r, run_detector(r, cfg)[1]) for r in recs])


# ----------------------------------------------------------------------------- settings search
def _suggest(trial) -> DetCfg:
    """Search space. Accel and gyro get their own bands (their spectra differ). Upper limits stay below 0.45 x 432 Hz."""
    bands = {}
    for name in ("acc", "gyr"):
        lo = trial.suggest_float(f"{name}_lo", 0.3, 60.0, log=True)
        width = trial.suggest_float(f"{name}_width", 1.5, 100.0, log=True)   # upper edge = lower edge x width
        bands[f"{name}_band"] = (round(lo, 2), round(min(190.0, lo * width), 2))
    hi = trial.suggest_float("hi", 2.0, 300.0, log=True)
    return DetCfg(**bands, hi=round(hi, 2), lo=round(hi * trial.suggest_float("lo_frac", 0.15, 0.95), 2),
                  on_s=round(trial.suggest_float("on_s", 0.003, 0.15, log=True), 4),
                  off_s=round(trial.suggest_float("off_s", 0.02, 0.8, log=True), 4),
                  tau_s=round(trial.suggest_float("tau_s", 0.01, 0.3, log=True), 4),
                  fuse=trial.suggest_categorical("fuse", ["max", "acc", "gyr"]))


FPM_LIMIT = 10.0   # false triggers per minute


def objective_value(m: dict, fa_limit: float, fpm_limit: float = FPM_LIMIT) -> float:
    """Highest recall with false alarms <= fa_limit AND false triggers <= fpm_limit per minute (many short false
    detections are as annoying as a long one, but barely count as time). Going over costs 20 points of recall per point
    of false alarm and 2 points per extra trigger/min: effectively hard limits that still show which way is "closer"."""
    return (m["recall"] - 20.0 * max(0.0, m["false_alarm"] - fa_limit)
            - 0.02 * max(0.0, m["false_per_min"] - fpm_limit))


def search(recs: list[Recording], fa_limit: float = 0.05, trials: int = 200, sampler: str = "tpe", seed: int = 0,
           progress=None, fpm_limit: float = FPM_LIMIT) -> tuple[DetCfg, dict, list[float]]:
    """Bayesian optimisation (Optuna TPE) of the detector settings, or random search for comparison.
    Only finger and still takes steer the search. Returns (best settings, their summary on `recs`, best-so-far curve)."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)
    fit = [r for r in recs if r.kind in ("finger", "rest")]
    if not any(r.kind == "finger" for r in fit):
        raise SystemExit("the search needs finger takes")
    smp = (optuna.samplers.TPESampler(seed=seed, multivariate=True, n_startup_trials=min(40, max(10, trials // 4)))
           if sampler == "tpe" else optuna.samplers.RandomSampler(seed=seed))
    study = optuna.create_study(direction="maximize", sampler=smp)
    seen, curve = {}, []

    def objective(trial):
        cfg = _suggest(trial)
        m = evaluate(fit, cfg)
        seen[trial.number] = cfg
        v = objective_value(m, fa_limit, fpm_limit)
        curve.append(max(v, curve[-1]) if curve else v)
        if progress and (trial.number + 1) % 25 == 0:
            progress(trial.number + 1, curve[-1])
        return v

    study.optimize(objective, n_trials=trials)
    best = seen[study.best_trial.number]
    return best, evaluate(recs, best), curve


def describe(c: DetCfg) -> str:
    return (f"acc {c.acc_band[0]:g}-{c.acc_band[1]:g} Hz, gyro {c.gyr_band[0]:g}-{c.gyr_band[1]:g} Hz, fuse {c.fuse}, "
            f"start {c.hi:g}x / stop {c.lo:g}x, on {c.on_s * 1000:.0f} ms, off {c.off_s * 1000:.0f} ms, "
            f"smoothing {c.tau_s * 1000:.0f} ms")


SUMMARY_HEADER = (
    f"{'':34s} |{'finger takes, hand still':^34s}|{'fingers+hand':^15s}|{'flagged, no finger truth':^25s}\n"
    f"{'':34s} | {'recall':>6} {'falseAl':>7} {'false/min':>9} {'onset':>7} | {'recall':>6} {'falseAl':>7}"
    f"| {'hand-only':>10} {'gesture':>10}")


def summary_row(name: str, m: dict) -> str:
    def f(v, d=2):
        return "-" if np.isnan(v) else f"{v:.{d}f}"

    onset = "-" if np.isnan(m["onset_s"]) else f"{m['onset_s'] * 1000:+.0f}ms"
    return (f"{name:34s} | {f(m['recall']):>6} {f(m['false_alarm'], 3):>7} {f(m['false_per_min'], 1):>9} {onset:>7} "
            f"| {f(m['moving_recall']):>6} {f(m['moving_false_alarm']):>7}| {f(m['hand_fire']):>10} "
            f"{f(m['gesture_fire']):>10}")


# ----------------------------------------------------------------------------- spectra
def psd(x: np.ndarray, fs: float, nperseg: int) -> tuple[np.ndarray, np.ndarray]:
    """Welch PSD of (n, 3) data, summed over axes."""
    f, p = signal.welch(signal.detrend(x, axis=0), fs=fs, nperseg=nperseg, axis=0)
    return f, p.sum(axis=1)
