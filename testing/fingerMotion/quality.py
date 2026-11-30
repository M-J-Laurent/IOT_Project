#!/usr/bin/env python
"""Is a recording good enough to use? One verdict per take: good / marginal / unusable.

  python quality.py --subject jay --tags main,day2             report every take (changes nothing)
  python quality.py --subject jay --tags main,day2 --write     also store the verdict in each take's .json, so that a
                                                               resumed `record.py session` re-records unusable takes

How the verdict is made:
  1. every check turns one measurement into 0..100: 100 at "fine" or better, 0 at "unusable" or worse, linear between
  2. a CATEGORY scores as its worst check
  3. any category at 0                                   -> unusable (one broken thing cannot be averaged away)
  4. otherwise score = average of the TWO WORST categories: below 40 -> unusable, below 75 -> marginal
     (an average of all of them would let several perfect categories hide two poor ones)

Nothing here looks at what a model predicts. Rejecting takes because a model gets them wrong would make its scores
look better without making it better.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import find_peaks

from dataio import DATA, SETTLE_S, Recording, load_all, sidecar
from labels import FINGERS, parse_path

MARGINAL_BELOW, UNUSABLE_BELOW = 75, 40
FINGER, MOVING, HAND, STILL = ("finger",), ("finger+hand",), ("hand", "gesture"), ("rest",)
ALL = FINGER + MOVING + HAND + STILL

# (measurement, category, kinds it applies to, value scoring 100, value scoring 0, what it means)
# The limits are judgment calls, placed using the spread of jay's finger takes in main, day2 and calib-day2.
CHECKS = [
    ("lost_pct",       "data",     ALL,    0.1,  1.0,  "% of samples lost on the way to the PC"),
    ("rate_low",       "data",     ALL,    0.98, 0.95, "measured / requested sample rate (too slow)"),
    ("rate_high",      "data",     ALL,    1.06, 1.10, "measured / requested sample rate (too fast: duplicated samples)"),
    ("max_gap_ms",     "data",     ALL,    20,   100,  "longest gap between samples, ms"),
    ("clip_pct",       "clipping", FINGER, 0.05, 0.5,  "% of the movement with a sensor at full scale"),
    ("clip_pct",       "clipping", MOVING, 0.5,  3.0,  "% of the movement with a sensor at full scale"),
    ("rest_gyro",      "rest",     ALL,    8,    30,   "rotation noise in the rest period, deg/s (the still reference)"),
    ("rest_acc",       "rest",     ALL,    0.06, 0.25, "acceleration noise in the rest period, g"),
    ("activity",       "signal",   FINGER, 2.5,  1.2,  "movement vs rest activity (is there any signal?)"),
    ("activity",       "signal",   HAND,   2.0,  1.1,  "movement vs rest activity (is there any signal?)"),
    ("activity",       "signal",   STILL,  2.0,  5.0,  "activity during the 'still' take vs its rest period"),
    ("cam_ok_pct",     "camera",   FINGER + MOVING, 98, 80, "% of the movement with the hand tracked by the camera"),
    ("reps_done",      "movement", FINGER, 0.9,  0.5,  "reps the camera saw / reps asked (worst asked finger)"),
    ("range_done",     "movement", FINGER, 0.6,  0.25, "camera movement range / range asked (median of asked fingers)"),
]
# measured and shown, never scored: follow = correlation between the camera path and the beeps. Drifting off the beat
# does not hurt camera labels, and fast takes with a low value still contained all their reps.


def measure(r: Recording) -> dict:
    t = r.t - r.t[0]
    sensor = r.meta["sensor"]
    move = (r.rel >= 0) & (r.rel <= r.move_dur)
    rest = (r.phase == "REST") & (t > SETTLE_S)
    if rest.sum() < r.fs * 0.5:
        raise ValueError(f"{r.name}: less than 0.5 s of rest after the first second")
    m = {}
    ratio = r.fs / sensor["rate_hz"]
    m["rate_low"] = m["rate_high"] = ratio
    m["lost_pct"] = 100.0 * np.clip(np.diff(r.df["seq"].to_numpy()) - 1, 0, None).sum() / len(t)
    m["max_gap_ms"] = 1000.0 * np.diff(t).max()
    full = (np.abs(r.acc).max(axis=1) >= 0.995 * sensor["accel_g"]) | \
           (np.abs(r.gyr).max(axis=1) >= 0.995 * sensor["gyro_dps"])
    m["clip_pct"] = 100.0 * full[move].mean()
    m["rest_gyro"] = r.gyr[rest].std(axis=0).sum()
    m["rest_acc"] = r.acc[rest].std(axis=0).sum()

    def act(x, mask):
        return np.sqrt((np.diff(x[mask], axis=0) ** 2).sum(axis=1).mean())

    m["activity"] = max(act(r.acc, move) / max(act(r.acc, rest), 1e-9), act(r.gyr, move) / max(act(r.gyr, rest), 1e-9))
    if r.has_cam:
        m["cam_ok_pct"] = 100.0 * r.df["cam_ok"].to_numpy()[move].mean()
    if r.has_cam and r.fingers:
        pos = median_filter(r.cam_positions(True), size=(max(3, int(0.08 * r.fs)) | 1, 1))
        around = (r.rel >= -0.2) & (r.rel <= r.move_dur + 1.0)      # people start and finish late
        reps, ranges, follows = [], [], []
        for j, f in enumerate(FINGERS):
            if f not in r.fingers:
                continue
            path = parse_path(r.fingers[f])
            span, sign = max(path) - min(path), 1 if path[1] > path[0] else -1
            if span == 0:
                continue
            x = sign * pos[around, j]
            peaks, _ = find_peaks(np.r_[x[0], x], prominence=0.25 * span)
            reps.append(len(peaks) / r.spec["reps"])
            ranges.append((np.percentile(pos[move, j], 97) - np.percentile(pos[move, j], 3)) / span)
            best = 0.0
            for lag in np.arange(-0.4, 1.21, 0.05):
                asked = np.interp(r.t - lag, r.t, r.nominal[:, j])[move]
                if pos[move, j].std() > 1e-6 and asked.std() > 1e-6:
                    best = max(best, np.corrcoef(pos[move, j], asked)[0, 1])
            follows.append(best)
        if reps:
            m.update(reps_done=min(reps), range_done=float(np.median(ranges)), follow=float(np.median(follows)))
    return {k: float(v) for k, v in m.items()}


def judge(kind: str, m: dict) -> dict:
    cats, reasons = {}, []
    for name, cat, kinds, fine, bad, text in CHECKS:
        if kind not in kinds or name not in m:
            continue
        s = float(np.clip(100.0 * (m[name] - bad) / (fine - bad), 0, 100))
        cats[cat] = min(cats.get(cat, 100.0), s)
        if s < MARGINAL_BELOW:
            reasons.append((s, f"{text}: {m[name]:.3g} (fine {'>=' if fine > bad else '<='} {fine:g}, "
                               f"unusable {'<=' if fine > bad else '>='} {bad:g})"))
    worst = sorted(cats.values())[:2]
    score = float(np.mean(worst)) if worst else 100.0
    if (worst and worst[0] <= 0) or score < UNUSABLE_BELOW:
        verdict = "unusable"
    elif score < MARGINAL_BELOW:
        verdict = "marginal"
    else:
        verdict = "good"
    return dict(verdict=verdict, score=round(score), categories={k: round(v) for k, v in cats.items()},
                reasons=[t for _, t in sorted(reasons)], metrics={k: round(v, 4) for k, v in m.items()})


def assess(r: Recording) -> dict:
    return judge(r.kind, measure(r))


def usable(recs: list[Recording]) -> tuple[list[Recording], list[tuple[Recording, dict]]]:
    """(takes to use, [(rejected take, its assessment)]). Always judged from the data with the current limits."""
    good, bad = [], []
    for r in recs:
        q = assess(r)
        if q["verdict"] == "unusable":
            bad.append((r, q))
        else:
            good.append(r)
    return good, bad


def card(q: dict) -> str:
    cats = "  ".join(f"{k} {v}" for k, v in q["categories"].items())
    lines = [f"  QUALITY: {q['verdict'].upper()}  (score {q['score']}/100)   [{cats}]"]
    lines += [f"    - {t}" for t in q["reasons"]]
    return "\n".join(lines)


def store(path: Path, q: dict):
    js = sidecar(path, ".json")
    meta = json.loads(js.read_text())
    meta["quality"] = q
    js.write_text(json.dumps(meta, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", help="recordings folder (default: data/ here)")
    ap.add_argument("--subject", help="comma list (default: all)")
    ap.add_argument("--tags", help="comma list (default: all)")
    ap.add_argument("--write", action="store_true", help="store each verdict in the take's .json")
    a = ap.parse_args()
    recs = load_all(Path(a.data) if a.data else DATA, a.subject.split(",") if a.subject else None,
                    a.tags.split(",") if a.tags else None)
    if not recs:
        raise SystemExit("no recordings found")
    counts, why = Counter(), Counter()
    for r in recs:
        q = assess(r)
        counts[r.tag, r.kind, q["verdict"]] += 1
        if q["verdict"] != "good":
            print(f"\n{r.tag}/{r.name[:75]}\n{card(q)}")
        if q["verdict"] == "unusable":
            for c, v in q["categories"].items():
                if v < UNUSABLE_BELOW:
                    why[c] += 1
        if a.write:
            store(r.path, q)
    print(f"\n{'session':12s} {'kind':12s} {'good':>5} {'marginal':>9} {'unusable':>9}")
    for tag, kind in sorted({k[:2] for k in counts}):
        print(f"{tag:12s} {kind:12s} " + " ".join(f"{counts[tag, kind, v]:>{w}}" for v, w in
                                                 (("good", 5), ("marginal", 9), ("unusable", 9))))
    total = Counter()
    for (_, _, v), n in counts.items():
        total[v] += n
    print(f"\ntotal: {len(recs)} takes - " + ", ".join(f"{total[v]} {v}" for v in ("good", "marginal", "unusable")))
    if why:
        print("categories below the unusable line in rejected takes: " + ", ".join(f"{k} {n}" for k, n in why.most_common()))
    if a.write:
        print("verdicts stored in the .json files")


if __name__ == "__main__":
    main()
