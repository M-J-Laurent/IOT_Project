#!/usr/bin/env python
"""Experiment 01: what sample stream should the hand tracker get when the sensor runs at ~416 Hz for the fingers?

Replays real recordings (fingerMotion CSVs) through the hand tracker (testing/handMotion/hand_tracker.py) and the
table-mode tracker (app/table.py) in three ways:
  full      every sample (~432 Hz)
  filtered  causal anti-alias low-pass, then every 4th sample (~108 Hz)   -> app/resample.py
  naive     every 4th sample, no filter

During FINGER-ONLY takes the hand is meant to be still, so anything the tracker reports as hand motion is disturbance
(finger vibration + real wobble; the wobble is identical for all three variants, so differences are due to the
processing). There is no external ground truth for orientation, so for HAND takes we only report how much the
variants disagree.

    python experiments/01_hand_tracker_rate/run.py [--data testing/fingerMotion/data] [--subject jay --tag main]
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "app"), str(ROOT / "testing" / "handMotion"), str(ROOT / "testing" / "fingerMotion")]

import hand_tracker as ht  # noqa: E402
from dataio import load_all  # noqa: E402
from resample import Decimator  # noqa: E402
from table import SegmentTracker  # noqa: E402

VARIANTS = ("full", "filtered", "naive")


def block_of(rec) -> np.ndarray:
    return np.column_stack([rec.df["seq"], rec.t * 1e6, rec.acc, rec.gyr]).astype(float)


def angle_deg(q1, q2) -> float:
    return math.degrees(2 * math.acos(min(1.0, abs(float(np.dot(q1, q2))))))


def replay(rec, variant: str, table: bool):
    x, fs = block_of(rec), rec.fs
    if variant == "filtered":
        x, fs = Decimator(fs, 4)(x), fs / 4
    elif variant == "naive":
        x, fs = x[::4], fs / 4
    if table:
        trk = SegmentTracker(fs=fs, table=True, beta=0.05, calib_s=2.0)
    else:
        trk = ht.Tracker(fs=fs, beta=0.05, leak=0.99 ** (100.0 / fs), calib_s=2.0)
    qs, ts, still, moving, pos = [], [], [], [], []
    t0 = time.perf_counter()
    for row in x:
        trk.update(tuple(row), 0.0)
        if trk.state == "tracking":
            qs.append(trk.q)
            ts.append(row[1] / 1e6)
            still.append(trk.stationary)
            moving.append(getattr(trk, "moving", False))
            pos.append(float(np.linalg.norm(trk.p)))
    cpu_us = (time.perf_counter() - t0) / len(x) * 1e6
    return dict(q=np.array(qs), t=np.array(ts), still=np.array(still), moving=np.array(moving), pos=np.array(pos),
                n_moves=getattr(trk, "n_moves", 0), cpu_us=cpu_us, fs=fs)


def summarize(recs):
    out = {v: dict(still=[], excursion=[], drift=[], pos=[], moving=[], moves=[], cpu=[], calibrated=0) for v in VARIANTS}
    for r in recs:
        for v in VARIANTS:
            a, b = replay(r, v, table=False), replay(r, v, table=True)
            o = out[v]
            o["cpu"].append(a["cpu_us"] * a["fs"] / 1e6 * 100)  # % of one core at this variant's rate
            if len(a["q"]) < 10 or len(b["q"]) < 10:
                continue
            o["calibrated"] += 1
            from_start = [angle_deg(a["q"][0], q) for q in a["q"][:: max(1, len(a["q"]) // 300)]]
            o["still"].append(a["still"].mean() * 100)
            o["excursion"].append(max(from_start))
            o["drift"].append(angle_deg(a["q"][0], a["q"][-1]))
            o["pos"].append(a["pos"].max() * 100)
            o["moving"].append(b["moving"].mean() * 100)
            o["moves"].append(b["n_moves"])
    return out


def disagreement(recs):
    """Orientation difference of 'filtered'/'naive' vs 'full' on takes where the hand really moves."""
    d = {v: [] for v in ("filtered", "naive")}
    for r in recs:
        ref = replay(r, "full", table=False)
        for v in d:
            a = replay(r, v, table=False)
            if len(a["q"]) < 10 or len(ref["q"]) < 10:
                continue
            idx = np.clip(np.searchsorted(ref["t"], a["t"]), 0, len(ref["t"]) - 1)
            err = [angle_deg(ref["q"][i], q) for i, q in zip(idx[::5], a["q"][::5])]
            d[v].append((float(np.median(err)), float(np.percentile(err, 95))))
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "testing" / "fingerMotion" / "data"))
    ap.add_argument("--subject", default="jay")
    ap.add_argument("--tag", default="main")
    a = ap.parse_args()
    recs = load_all(Path(a.data), [a.subject], [a.tag])
    finger = [r for r in recs if r.kind == "finger"]
    hand = [r for r in recs if r.kind in ("hand", "finger+hand")]
    if not finger:
        raise SystemExit("no finger recordings found")
    fs = float(np.median([r.fs for r in recs]))
    dec = Decimator(fs, 4)

    L = ["# Experiment 01: sample stream for the hand tracker", "",
         f"_{time.strftime('%Y-%m-%d')}; data: {a.subject}/{a.tag}, sensor ~{fs:.0f} Hz. "
         f"'filtered' = 4th-order Butterworth low-pass at {dec.cutoff_hz:.0f} Hz (group delay {dec.delay_ms:.1f} ms), "
         f"then every 4th sample ({dec.fs_out:.0f} Hz)._", "",
         f"## Finger-only takes (n={len(finger)}): the hand is meant to be still", "",
         "| metric (median over takes) | full | filtered | naive | better |", "|---|---|---|---|---|"]
    s = summarize(finger)
    rows = [("tracker says 'at rest' (% of time)", "still", "higher"),
            ("max orientation excursion from start (deg)", "excursion", "lower"),
            ("orientation change start -> end (deg)", "drift", "lower"),
            ("max position excursion (cm)", "pos", "lower"),
            ("table mode: time judged 'moving' (%)", "moving", "lower"),
            ("table mode: false moves per take", "moves", "lower"),
            ("tracker CPU (% of one core)", "cpu", "lower")]
    for label, key, better in rows:
        L.append(f"| {label} | " + " | ".join(f"{np.median(s[v][key]):.2f}" if s[v][key] else "n/a" for v in VARIANTS)
                 + f" | {better} |")
    L.append("| takes where calibration finished | " + " | ".join(f"{s[v]['calibrated']}/{len(finger)}" for v in VARIANTS) + " | higher |")
    L += ["", "Mean over takes (shows the outliers the median hides):", "",
          "| metric | full | filtered | naive |", "|---|---|---|---|"]
    for label, key, _ in rows[:6]:
        L.append(f"| {label} | " + " | ".join(f"{np.mean(s[v][key]):.2f}" if s[v][key] else "n/a" for v in VARIANTS) + " |")
    if hand:
        L += ["", f"## Takes with real hand motion (n={len(hand)}): how much do the variants disagree with 'full'?", "",
              "No external reference, so this only shows whether downsampling changes the answer.", "",
              "| variant | orientation difference, median (deg) | 95th percentile (deg) |", "|---|---|---|"]
        for v, vals in disagreement(hand).items():
            L.append(f"| {v} | {np.median([x[0] for x in vals]):.2f} | {np.median([x[1] for x in vals]):.2f} |")
    text = "\n".join(L) + "\n"
    out = Path(__file__).with_name("results.md")
    out.write_text(text, encoding="utf-8")
    print(text)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
