"""Estimate the residual delay between camera and IMU by correlating 'how much is moving' in both."""
from __future__ import annotations

import numpy as np
from scipy import signal


def _z(x):
    return (x - x.mean()) / (x.std() + 1e-12)


def estimate_cam_delay(t_imu, acc, gyr, t_cam, pos, fs_imu, max_lag=0.6, grid_hz=50.0):
    """All times in seconds on the same clock. Returns (delay_s, correlation).

    delay > 0 means the camera sees an event `delay` seconds *after* the IMU does (typical: webcam latency).
    """
    t0, t1 = max(t_imu[0], t_cam[0]), min(t_imu[-1], t_cam[-1])
    if t1 - t0 < 3 * max_lag:
        return float("nan"), float("nan")
    grid = np.arange(t0, t1, 1 / grid_hz)

    sos = signal.butter(2, 2.0, "highpass", fs=fs_imu, output="sos")
    energy = np.linalg.norm(signal.sosfilt(sos, gyr, axis=0), axis=1) / 50 + np.linalg.norm(signal.sosfilt(sos, acc, axis=0), axis=1)
    k = max(1, int(0.15 * fs_imu))
    energy = np.convolve(energy, np.ones(k) / k, mode="same")
    imu = _z(np.interp(grid, t_imu, energy))

    speed = np.abs(np.gradient(pos, t_cam, axis=0)).sum(axis=1)
    kc = max(1, int(0.15 * grid_hz))
    cam_feat = np.interp(grid, t_cam, speed)
    cam_feat = _z(np.convolve(cam_feat, np.ones(kc) / kc, mode="same"))

    n = int(max_lag * grid_hz)
    lags = np.arange(-n, n + 1)
    corr = np.array([np.mean(imu[max(0, -s):len(imu) - max(0, s)] * cam_feat[max(0, s):len(cam_feat) - max(0, -s)]) for s in lags])
    best = int(np.argmax(corr))
    return float(lags[best] / grid_hz), float(corr[best])
