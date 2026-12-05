"""E1: are stage 3's camera answers any good? (1) how many degrees each half of the 0..1 scale stands for,
(2) how much of the target's variation comes from the sensitive upper half, (3) camera-vs-sensor timing per take.

    python experiments/14_stage3/e1_labels.py        (app venv)
"""
from __future__ import annotations

import numpy as np

from common import FINGERS, SESSIONS, calib_for, finger_takes, take_offset

for tag in SESSIONS:
    takes = finger_takes(tag)
    calibs = {str(calib_for(r)): calib_for(r) for r in takes}
    print(f"\n== {tag}: {len(takes)} takes, {len(calibs)} camera calibration(s)")
    for c in calibs.values():
        print("   degrees per half of the scale (open->rest / rest->curl): " + "  ".join(
            f"{f[:2]} {'-' if c[f]['open'] is None else round(c[f]['rest'] - c[f]['open'])}/"
            f"{round(c[f]['curl'] - c[f]['rest'])}" for f in FINGERS))
    above, total = 0.0, 0.0
    for r in takes:
        pos = r.cam_positions()
        for j, f in enumerate(FINGERS):
            if f in r.fingers:
                p = pos[r.phase == "MOVE", j]
                n = int(0.5 * r.fs)
                d = p[n:] - p[:-n]
                hi = np.maximum(p[n:], p[:-n]) > 0.55
                above += float((d[hi] ** 2).sum())
                total += float((d ** 2).sum())
    print(f"   share of the target's squared size from windows reaching above rest: {above / total:.0%}")
    off, peak = zip(*[take_offset(r) for r in takes])
    off, peak = np.array(off), np.array(peak)
    good = peak > 0.3
    print(f"   camera behind sensor (s), takes with a clear match {good.sum()}/{len(good)}: median "
          f"{np.median(off[good]):+.2f}, 10th..90th pct {np.percentile(off[good], 10):+.2f}..{np.percentile(off[good], 90):+.2f}; "
          f"match strength median {np.median(peak):.2f}")
