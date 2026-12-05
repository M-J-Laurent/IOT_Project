"""E2: does fixing the camera answers help? The same model (stage 3's: gradient boosting on 88 features), four targets:

  T0 now        change in the 0..1 camera position over the window (what the app is trained on)
  T1 timing     T0, with each take's camera shifted to match the sensor's timing
  T2 linear     change in curl on ONE scale (angle / the finger's rest-to-curl range), single-frame glitches removed
  T3 both       T2 + timing

Leave one session out (main, day2, day3). All targets are scored on the SAME windows. A different target is a different
question, so also compare the scale-free columns (correlation, direction).
    python experiments/14_stage3/e2_targets.py [targets ...]
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from common import SESSIONS
from lib import load, report, run_session

TARGETS = ("T0", "T1", "T2", "T3")


def job(args):
    target, test = args
    return target, test, run_session(test, target=target, feats="base", model="hgb")


if __name__ == "__main__":
    for t in SESSIONS:
        load(t)                                         # build the cache once
    jobs = [(g, t) for g in (sys.argv[1:] or TARGETS) for t in SESSIONS]
    got: dict = {}
    with ProcessPoolExecutor(6) as pool:
        for target, test, out in pool.map(job, jobs):
            got.setdefault(target, {})[test] = out
    for target, parts in got.items():
        report(f"E2 {target}", parts)
