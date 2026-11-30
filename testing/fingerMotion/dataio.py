"""Load recordings written by record.py (CSV + JSON sidecar [+ .cam.csv]) for analysis."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import cam as camlib  # only its pure functions are used here (no camera/mediapipe import)
from labels import FINGERS, PRE_REST_S

DATA = Path(__file__).parent / "data"
SETTLE_S = 1.0  # ignore the first second of a recording (filter start-up, hand settling after pressing Enter)


def recording_base(csv: Path) -> str:
    """File name without .csv / .csv.gz (shared recordings are gzip-compressed; pandas reads them directly)."""
    return csv.name[: -len(".csv.gz")] if csv.name.endswith(".csv.gz") else csv.name[: -len(".csv")]


def sidecar(csv: Path, ext: str) -> Path:
    """The file that belongs to a recording: sidecar(p, '.json'), sidecar(p, '.cam.csv') (plain or .gz)."""
    p = csv.parent / (recording_base(csv) + ext)
    gz = p.with_name(p.name + ".gz")
    return gz if (ext.endswith(".csv") and not p.exists() and gz.exists()) else p


class Recording:
    def __init__(self, csv: Path):
        self.path = Path(csv)
        self.meta = __import__("json").loads(sidecar(self.path, ".json").read_text())
        self.df = pd.read_csv(self.path)
        d = self.df
        self.t = d["t_s"].to_numpy(float)
        self.fs = (len(self.t) - 1) / (self.t[-1] - self.t[0])  # measured, not nominal
        self.acc = d[["aX", "aY", "aZ"]].to_numpy(float)
        self.gyr = d[["gX", "gY", "gZ"]].to_numpy(float)
        self.phase = d["phase"].to_numpy()
        self.nominal = d[list(FINGERS)].to_numpy(float)
        spec = self.meta["spec"]
        self.spec = spec
        self.subject, self.tag, self.kind, self.speed = spec["subject"], spec["tag"], spec["kind"], spec["speed"]
        self.fingers: dict = spec["fingers"]
        self.move_start = self.meta["move_start_t_s"]
        self.move_dur = self.meta["move_duration_s"]
        self.rel = self.t - self.move_start  # 0 = movement start

    @property
    def name(self) -> str:
        return recording_base(self.path)

    @property
    def rate_hz(self) -> int:
        return self.meta["sensor"]["rate_hz"]

    @property
    def has_cam(self) -> bool:
        return "cam_thumb" in self.df.columns

    @property
    def rest_mask(self) -> np.ndarray:
        """Initial still baseline, minus the settling time."""
        return (self.phase == "REST") & (self.t - self.t[0] > SETTLE_S)

    def lagged_nominal(self, lag_s: float = 0.15) -> np.ndarray:
        """Nominal positions delayed by typical human reaction lag (the finger follows the beep, not precedes it)."""
        return np.stack([np.interp(self.t - lag_s, self.t, self.nominal[:, j]) for j in range(5)], axis=1)

    def cam_positions(self, anchor: bool = True) -> np.ndarray | None:
        """Camera positions on the IMU timeline. anchor=True re-baselines each take so its initial still
        period reads the calibrated rest pose (0.5) - fixes drift in how the hand is held between takes."""
        if not self.has_cam:
            return None
        plain = self.df[[f"cam_{f}" for f in FINGERS]].to_numpy(float)
        raw_path = sidecar(self.path, ".cam.csv")
        # calibrations differ between sessions (a re-run camcalib overwrites the subject's file), so use, in order: the
        # one stored in this take, the session folder's copy, then the subject's latest (old recordings only)
        calib = (self.meta.get("cam_calib") or camlib.load_calib(self.path.parent.name, self.path.parents[1])
                 or camlib.load_calib(self.subject, self.path.parents[2]))
        if not anchor or not raw_path.exists() or calib is None:
            return plain
        c = pd.read_csv(raw_path)
        c = c[c.valid == 1]
        ct = c.t_rel_s.to_numpy(float)
        ang = c[[f"ang_{f}" for f in FINGERS]].to_numpy(float)
        sel = (ct > -PRE_REST_S + SETTLE_S) & (ct < -0.3)
        if sel.sum() < 5:
            return plain
        rest_ang = np.array([calib[f]["rest"] for f in FINGERS])
        adjusted = ang - (np.median(ang[sel], axis=0) - rest_ang)
        pos = camlib.angles_to_pos(adjusted, calib)
        return np.stack([np.interp(self.rel, ct, pos[:, j]) for j in range(5)], axis=1)


def _cam_moving(self, anchor: bool = True, smooth_s: float = 0.25, window_s: float = 0.5) -> np.ndarray | None:
    """(n, 5) bool: which fingers the camera sees moving. Positions are median-filtered (webcam tracking is jittery),
    then a finger counts as moving where its range over `window_s` exceeds max(0.12, 1.5 x the still-baseline range),
    capped at 0.25."""
    from scipy.ndimage import maximum_filter1d, median_filter, minimum_filter1d

    pos = self.cam_positions(anchor)
    if pos is None:
        return None
    pos = median_filter(pos, size=(max(1, int(smooth_s * self.fs)) | 1, 1), mode="nearest")
    w = max(2, int(window_s * self.fs))
    rng = maximum_filter1d(pos, w, axis=0) - minimum_filter1d(pos, w, axis=0)
    base = np.percentile(rng[self.rest_mask], 95, axis=0) if self.rest_mask.sum() > 10 else 0.0
    thr = np.clip(1.5 * base, 0.12, 0.25)
    return rng > thr


Recording.cam_moving = _cam_moving


def load_all(root: Path = DATA, subjects: list[str] | None = None, tags: list[str] | None = None) -> list[Recording]:
    """root: a data folder (<subject>/<session>/...), or the repo's shared/ folder to search every owner's data."""
    out = []
    roots = sorted(Path(root).glob("*/data")) or [Path(root)]
    for csv in sorted(c for r in roots for c in r.glob("*/*/*.csv*")):
        if not csv.name.endswith((".csv", ".csv.gz")) or csv.name.endswith((".cam.csv", ".cam.csv.gz")):
            continue
        if not sidecar(csv, ".json").exists():
            continue
        subject, tag = csv.parents[1].name, csv.parent.name
        if (subjects and subject not in subjects) or (tags and tag not in tags):
            continue
        out.append(Recording(csv))
    return out
