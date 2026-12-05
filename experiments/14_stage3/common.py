"""Shared loading for the stage 3 experiments. Reads recordings only."""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal
from scipy.ndimage import median_filter, uniform_filter1d

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "testing" / "fingerMotion"))
import cam as camlib  # noqa: E402
import quality  # noqa: E402
from dataio import DATA, load_all, sidecar  # noqa: E402
from labels import FINGERS  # noqa: E402

warnings.filterwarnings("ignore")
SESSIONS = ("main", "day2", "day3")          # the sessions with camera answers for single / all finger takes
_takes: dict = {}


def finger_takes(tag: str) -> list:
    if tag not in _takes:
        _takes[tag] = [r for r in quality.usable(load_all(DATA, ["jay"], [tag]))[0]
                       if r.kind == "finger" and r.has_cam and sidecar(r.path, ".cam.csv").exists()]
    return _takes[tag]


def calib_for(r) -> dict:
    """The same choice dataio.Recording.cam_positions makes."""
    return (r.meta.get("cam_calib") or camlib.load_calib(r.path.parent.name, r.path.parents[1])
            or camlib.load_calib(r.subject, r.path.parents[2]))


def camera_angles(r) -> tuple[np.ndarray, np.ndarray]:
    """(camera times relative to movement start, curl score in degrees-like units (n, 5)) on the camera's own clock."""
    c = pd.read_csv(sidecar(r.path, ".cam.csv"))
    c = c[c.valid == 1]
    return c.t_rel_s.to_numpy(float), c[[f"ang_{f}" for f in FINGERS]].to_numpy(float)


def imu_activity(r) -> np.ndarray:
    """How much the sensor is being shaken, smoothed over 0.1 s: finger motion above 3 Hz, accel and gyro."""
    sos = signal.butter(2, 3, "highpass", fs=r.fs, output="sos")
    a = np.linalg.norm(signal.sosfiltfilt(sos, r.acc, axis=0), axis=1)
    g = np.linalg.norm(signal.sosfiltfilt(sos, r.gyr, axis=0), axis=1)
    out = a / (np.median(a) + 1e-9) + g / (np.median(g) + 1e-9)
    return uniform_filter1d(out, max(1, int(0.1 * r.fs)))


def take_offset(r, lags=np.arange(-0.5, 0.501, 0.01)) -> tuple[float, float]:
    """How far the camera's finger speed lags the sensor's shaking, in seconds, and the correlation there. Positive:
    the camera shows the movement later. This also includes any real physical delay between the two."""
    ct, ang = camera_angles(r)
    moving = [FINGERS.index(f) for f in r.fingers]
    ang = median_filter(ang, size=(5, 1), mode="nearest")
    speed = np.abs(np.gradient(ang[:, moving], axis=0)).sum(axis=1)
    speed = uniform_filter1d(speed, 3)
    act = imu_activity(r)
    m = (r.rel > -1.0) & (r.rel < r.move_dur + 1.0)
    cc = [np.corrcoef(np.interp(r.rel[m] + L, ct, speed), act[m])[0, 1] for L in lags]
    k = int(np.nanargmax(cc))
    return float(lags[k]), float(cc[k])
