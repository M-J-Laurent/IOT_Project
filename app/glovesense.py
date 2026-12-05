#!/usr/bin/env python3
"""GloveSense combined app: hand tracking (testing/handMotion) + fingers (testing/fingerMotion) from ONE board.

The board runs the fingerMotion firmware. Run everything from this app/ folder:

  python glovesense.py check                         is the board talking? are the numbers sane?
  python glovesense.py latency                       USB round trip           -> results/latency.json
  python glovesense.py record -o still.csv -s 120    raw samples in the hand tracker's CSV format (for its analyze)
  python glovesense.py protractor                    guided 0 / 45 / 90 deg accuracy test -> results/protractor.md
  python glovesense.py ruler                         table mode: slide 10 / 20 / 30 cm along a ruler -> results/ruler.md
  python glovesense.py live --table                  hand slides around on a table (position tracked per move)
  python glovesense.py live                          3D hand: hand from the IMU, fingers from the keyboard (fake)
  python glovesense.py live --fingers detect         ... fingers: live finger-motion detector
  python glovesense.py live --fingers model          ... fingers: the trained model (testing/fingerMotion/live.py)
  python glovesense.py live --fingers trained        ... fingers: models from train_fingers.py / shared/<owner>/models
  python glovesense.py bench --fingers trained       time the whole pipeline (add --port fake or replay:<csv>)

Add --port fake to try anything without the board, or --port replay:<recording.csv> to play back real data.
Data path: app/pipeline.py (one reader thread, a hand worker and a finger worker). Results go to app/results/.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np

from glove import open_glove
import fingers as fingerlib
from pipeline import Pipeline
from scene import MOUNTS, LiveController
from table import SegmentTracker
import hand_tracker as ht  # testing/handMotion/hand_tracker.py (on sys.path via glove.py)

RESULTS = Path(__file__).resolve().parent / "results"


def connect(a):
    # record defaults to 104/s: matches the hand tracker's analysis (and the slides' 100 Hz); everything else 416/s
    rate = a.rate or (104 if a.cmd == "record" else 416)
    g = open_glove(a.port, rate, 4, a.gyro_dps)
    print(f"Connected: {g.describe()}")
    return g


def make_tracker(fs: float, one_way_s: float = 0.003, table: bool = False, flat: bool = True) -> ht.Tracker:
    if table:  # position from short stop->move->stop pieces (app/table.py); flat = hand stays on the table (no up/down)
        loose = {} if flat else dict(still_g=0.02, still_dps=12.0)   # in the air a held hand is never perfectly still
        return SegmentTracker(fs=fs, table=flat, beta=0.05, calib_s=2.0, one_way_s=one_way_s, **loose)
    # leak is "per sample" in the tracker and was tuned at 100 Hz: keep the same decay per second at any rate
    return ht.Tracker(fs=fs, beta=0.05, leak=0.99 ** (100.0 / fs), calib_s=2.0, one_way_s=one_way_s)


# ============================================================ check
def cmd_check(a):
    g = connect(a)
    g.start()
    rows, t0 = [], time.perf_counter()
    try:
        while time.perf_counter() - t0 < a.seconds:
            rows += g.read()
    finally:
        g.close()
    if len(rows) < 10:
        raise SystemExit("Hardly any samples arrived. Re-plug the board, re-upload the fingerMotion firmware, close the Serial Monitor.")
    s = np.array(rows, float)
    lost = int(np.clip(np.diff(s[:, 0]) - 1, 0, None).sum())
    rate = len(s) / a.seconds
    acc, gyr = s[:, 2:5].mean(0), s[:, 5:8].mean(0)
    amag = float(np.linalg.norm(acc))
    print(f"samples: {len(s)} in {a.seconds:.0f} s = {rate:.0f}/s (asked for {g.cfg.rate_hz}), lost {lost}")
    print(f"accel mean (g):     {acc[0]:+.3f} {acc[1]:+.3f} {acc[2]:+.3f}   |a| = {amag:.3f} (should be ~1.00 when still)")
    print(f"gyro mean (deg/s):  {gyr[0]:+.2f} {gyr[1]:+.2f} {gyr[2]:+.2f}   (a few deg/s of offset is normal)")
    ok = abs(amag - 1) < 0.1 and rate > 0.9 * g.cfg.rate_hz and lost == 0
    print("RESULT: OK" if ok else "RESULT: something is off (keep the board still; if samples are lost, see app/README.md)")


# ============================================================ latency
def cmd_latency(a):
    g = connect(a)
    try:
        print(f"Sending {a.n} pings...")
        r = g.ping_ms(a.n)
    finally:
        g.close()
    res = dict(rtt_median_ms=float(np.median(r)), rtt_p95_ms=float(np.percentile(r, 95)), rtt_min_ms=float(r.min()),
               one_way_est_ms=float(np.median(r) / 2), n=int(len(r)))
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "latency.json").write_text(json.dumps(res, indent=2))
    print(f"USB round trip: median {res['rtt_median_ms']:.2f} ms, p95 {res['rtt_p95_ms']:.2f} ms  ->  one-way ~ "
          f"{res['one_way_est_ms']:.2f} ms   saved results/latency.json")


# ============================================================ record
def cmd_record(a):
    g = connect(a)
    print(f"Recording {a.seconds:.0f} s to {a.out}. Starting in 3...", end="", flush=True)
    for k in (2, 1):
        time.sleep(1)
        print(f" {k}...", end="", flush=True)
    time.sleep(1)
    print(" GO")
    g.start()
    n, t0, last = 0, time.perf_counter(), -1
    try:
        with open(a.out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(ht.CSV_HEADER)
            while (el := time.perf_counter() - t0) < a.seconds:
                for s in g.read():
                    w.writerow([f"{el:.6f}", s[0], s[1], *(f"{v:.5f}" for v in s[2:5]), *(f"{v:.3f}" for v in s[5:8])])
                    n += 1
                if int(el) != last:
                    last = int(el)
                    print(f"\r  {last:4d}/{a.seconds:.0f} s   {n} samples", end="", flush=True)
    finally:
        g.close()
    print(f"\nSaved {n} samples ({n / a.seconds:.1f}/s) -> {a.out}")


def quat_angle_deg(q1, q2) -> float:
    d = abs(sum(x * y for x, y in zip(q1, q2)))
    return math.degrees(2 * math.acos(min(1.0, d)))


# ============================================================ protractor
def cmd_protractor(a):
    g = connect(a)
    tracker = make_tracker(g.fs)
    feed = Pipeline(g, tracker, hist_s=1.0)
    targets = [0, 45, 90, 0]
    rows = []
    try:
        feed.start()
        print("\nPut the board flat on the protractor's 0 deg line and keep it still...")
        t_end = time.perf_counter() + 15
        while tracker.snapshot()["state"] != "tracking":
            if time.perf_counter() > t_end:
                raise SystemExit("Calibration never finished: the board has to be completely still for 2 s.")
            time.sleep(0.05)
        print("Calibrated.\n")
        ref_q = ref_a = None
        t0 = time.perf_counter()
        for i, tgt in enumerate(targets):
            input(f"[{i + 1}/{len(targets)}] Tilt the board to {tgt} deg (hinge along one edge), hold it still, press Enter ")
            qs, t_m = [], time.perf_counter()
            while time.perf_counter() - t_m < 1.0:   # average over 1 s
                qs.append(tracker.snapshot()["q"])
                time.sleep(0.01)
            acc = feed.window()[:, :3].mean(0)
            if ref_q is None:
                ref_q, ref_a = qs[-1], acc
            ang = float(np.mean([quat_angle_deg(ref_q, q) for q in qs]))
            acc_ang = math.degrees(math.acos(np.clip(np.dot(acc, ref_a) / np.linalg.norm(acc) / np.linalg.norm(ref_a), -1, 1)))
            rows.append((tgt, ang, abs(ang - tgt), acc_ang, time.perf_counter() - t0))
            print(f"      tracker says {ang:5.1f} deg  (error {abs(ang - tgt):4.1f} deg)   accel-only {acc_ang:5.1f} deg")
    finally:
        feed.stop()
    worst = max(r[2] for r in rows)
    L = ["# Protractor test", f"_{time.strftime('%Y-%m-%d %H:%M')}, {g.describe()}_", "",
         "| target (deg) | tracker (deg) | error (deg) | accel-only (deg) | time (s) |", "|---|---|---|---|---|"]
    L += [f"| {t} | {m:.1f} | {e:.1f} | {c:.1f} | {s:.0f} |" for t, m, e, c, s in rows]
    L += ["", f"**Worst error: {worst:.1f} deg -> {'PASS' if worst < 5 else 'FAIL'} (goal: under 5 deg)**", "",
          "The first 0 deg is the reference; the last 0 deg shows how well it comes back (drift).", ""]
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "protractor.md").write_text("\n".join(L))
    print(f"\nWorst error {worst:.1f} deg -> {'PASS' if worst < 5 else 'FAIL'}   saved results/protractor.md")


# ============================================================ ruler (table mode accuracy)
def cmd_ruler(a):
    g = connect(a)
    tracker = make_tracker(g.fs, table=True)
    feed = Pipeline(g, tracker)
    steps = [(10, "out to the 10 cm mark"), (10, "back to 0"), (20, "out to the 20 cm mark"), (20, "back to 0"),
             (30, "out to the 30 cm mark"), (30, "back to 0")]
    rows = []

    def rest_pos():
        t_end = time.perf_counter() + 3
        while time.perf_counter() < t_end:
            s = tracker.snapshot()
            if not s["moving"] and s["stationary"]:
                return s["p"][:2].copy()
            time.sleep(0.02)
        print("      (still settling - keep the hand completely still next time before pressing Enter)")
        return tracker.snapshot()["p"][:2].copy()

    try:
        feed.start()
        print("\nLay a ruler on the table. Glove hand flat on the table, a fingertip (or the board's edge) on the 0 cm mark.")
        print("Keep it completely still...")
        t_end = time.perf_counter() + 15
        while tracker.snapshot()["state"] != "tracking":
            if time.perf_counter() > t_end:
                raise SystemExit("Calibration never finished: the hand has to be completely still for 2 s.")
            time.sleep(0.05)
        print("Home set.\n")
        prev = home = rest_pos()
        for i, (tgt, text) in enumerate(steps):
            input(f"[{i + 1}/{len(steps)}] Slide your hand along the ruler {text} in one smooth move, stop, "
                  "hold still, then press Enter (other hand) ")
            p = rest_pos()
            d = float(np.linalg.norm(p - prev)) * 100
            rows.append((text, tgt, d, abs(d - tgt), float(np.linalg.norm(p - home)) * 100))
            print(f"      measured {d:5.1f} cm  (error {abs(d - tgt):4.1f} cm)   distance from home {rows[-1][4]:5.1f} cm")
            prev = p
    finally:
        feed.stop()
    errs = [r[3] for r in rows]
    L = ["# Ruler test (table mode)", f"_{time.strftime('%Y-%m-%d %H:%M')}, {g.describe()}_", "",
         "| move | target (cm) | measured (cm) | error (cm) | from home after (cm) |", "|---|---|---|---|---|"]
    L += [f"| {t} | {tg} | {d:.1f} | {e:.1f} | {h:.1f} |" for t, tg, d, e, h in rows]
    L += ["", f"**Per-move error: median {np.median(errs):.1f} cm, worst {max(errs):.1f} cm.** "
          f"After returning home {len(rows) // 2} times the estimate is {rows[-1][4]:.1f} cm from home (built-up drift).", ""]
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "ruler.md").write_text("\n".join(L))
    print(f"\nPer-move error: median {np.median(errs):.1f} cm, worst {max(errs):.1f} cm   saved results/ruler.md")


# ============================================================ live 3D hand
def pick_renderer(name: str):
    """'gl' (GPU, default) or 'mpl'. 'auto' falls back to matplotlib if the OpenGL packages are missing."""
    if name in ("auto", "gl"):
        try:
            import render_gl
            return "gl", render_gl.run
        except ImportError as e:
            if name == "gl":
                raise SystemExit(f"The GPU renderer needs PySide6, pyqtgraph and PyOpenGL ({e}). Run setup again, "
                                 "or use --renderer mpl.")
            print(f"GPU renderer unavailable ({e}); using matplotlib (slow).")
    import render_mpl
    return "mpl", render_mpl.run


def make_source(a, fs: float):
    if a.fingers == "trained":
        return fingerlib.ModelFingers(fs, "trained", mode=a.finger_mode, path=a.finger_model,
                                      min_conf=a.finger_confidence)
    return fingerlib.SOURCES[a.fingers](fs)


def cmd_live(a):
    kind, render = pick_renderer(a.renderer)
    g = connect(a)
    one_way = float(g.ping_ms(20).min()) / 2000.0
    print(f"USB one-way ~{one_way * 1000:.1f} ms")
    a.table = a.table or bool(a.points)
    if a.points and a.size and len(a.size.lower().split("x")) != (2 if a.points == 4 else 3):
        raise SystemExit(f"--size needs {'2 numbers (e.g. 27.9x21.6)' if a.points == 4 else '3 numbers (e.g. 30x20x15)'} "
                         f"for {a.points} points")
    # the hand path gets every sample by default (experiments/01: filtering/decimating changes nothing but adds delay)
    tracker = make_tracker(g.fs / a.hand_decimate, one_way, table=a.table, flat=True)  # setup starts on the table
    src = make_source(a, g.fs)
    print(f"Fingers: {src.name}   renderer: {kind}")
    if getattr(src, "calibrator", None):
        # asked for with --calibrate; otherwise offered on a normal run with the real board (not bench / replay / fake)
        wanted = a.calibrate or (a.cmd == "live" and not (a.no_calibrate or g.fake or a.duration or a.frames))
        if wanted and not src.calibrator.available:
            src.calibrator.auto = True
            print("Finger calibration starts after the still reference (about 1 minute). Press k to skip it.")
        elif wanted:
            print(f"No finger calibration: {src.calibrator.available}")
    pipe = Pipeline(g, tracker, source=src, hist_s=0.5, hand_factor=a.hand_decimate, log_path=a.log,
                    spring_s=0.0 if (a.free_position or a.table) else a.spring)
    ctl = LiveController(a, pipe, g, src)
    inject = dict(kv.split(":") for kv in a.test_keys.split(",")) if a.test_keys else None
    if a.frames and not a.save:
        RESULTS.mkdir(exist_ok=True)
        a.save = str(RESULTS / "live_snapshot.png")
    report = None
    try:
        render(ctl, duration=a.duration, frames=a.frames, save=a.save, inject=inject, on_ready=pipe.start)
        report = ctl.report()  # before stop(), so the rates cover only the running time
    finally:
        pipe.stop()
        if a.log:
            print(f"Logged samples -> {a.log}")
    if report is None:
        return
    report.update(renderer=kind, fingers=a.fingers, hand_decimate=a.hand_decimate, rate_hz=g.fs,
                  source=g.describe(), one_way_usb_ms=one_way * 1000, simulated=bool(g.fake))
    print_report(report)
    if a.report:
        Path(a.report).parent.mkdir(parents=True, exist_ok=True)
        Path(a.report).write_text(json.dumps(report, indent=2))
    if ctl.all_lat and not (a.frames or a.duration):  # a normal interactive run: keep the latency numbers
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / "live_latency.json").write_text(json.dumps(dict(
            sample_to_frame_median_ms=report["sample_to_frame_median_ms"],
            sample_to_frame_p95_ms=report["sample_to_frame_p95_ms"], one_way_usb_ms=one_way * 1000,
            frames=report["frames"], simulated=bool(g.fake), rate_hz=g.fs, renderer=kind), indent=2))


def print_report(r: dict):
    p = r["pipeline"]
    print(f"\n--- pipeline report ({p['seconds']:.0f} s, renderer {r['renderer']}) ---")
    print(f"samples {p['samples']} = {p['rate_hz']:.0f}/s, lost {p['lost']}, backlog at end: hand {p['hand_backlog']}, "
          f"finger {p['finger_backlog']}")
    print(f"render {r['render_fps']:.1f} frames/s; sample->frame latency median {r['sample_to_frame_median_ms']:.1f} ms, "
          f"p95 {r['sample_to_frame_p95_ms']:.1f} ms")
    for key, label in (("hand_lag", "hand tracker done after sample arrived"), ("finger_lag", "finger result after sample arrived"),
                       ("infer", "model run time"), ("infer_interval", "time between model runs"), ("read_gap", "reader loop gap")):
        t = p[key]
        if t["n"]:
            print(f"  {label:42s} median {t['median']:7.2f} ms   p95 {t['p95']:7.2f}   max {t['max']:7.2f}")
    if p["skipped_hops"]:
        print(f"  model runs skipped because the previous one was still busy: {p['skipped_hops']}")
    for e in p["errors"]:
        print("  ERROR:", e)


def cmd_bench(a):
    """The live view for a fixed time, then the timing report."""
    a.duration = a.duration or a.seconds
    if not a.report:
        RESULTS.mkdir(exist_ok=True)
        a.report = str(RESULTS / "bench.json")
    cmd_live(a)
    print(f"saved {a.report}")


# ============================================================ CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default="auto", help="auto | /dev/cu.usbmodemXXXX | COM5 | fake")
    ap.add_argument("--rate", type=int, help="samples per second (default 416; 104 for record)")
    ap.add_argument("--gyro-dps", type=int, default=1000, choices=[500, 1000, 2000])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("check")
    p.add_argument("-s", "--seconds", type=float, default=3)
    p.set_defaults(fn=cmd_check)
    p = sub.add_parser("latency")
    p.add_argument("-n", type=int, default=200)
    p.set_defaults(fn=cmd_latency)
    p = sub.add_parser("record", help="raw samples for testing/handMotion/hand_tracker.py analyze")
    p.add_argument("-o", "--out", required=True)
    p.add_argument("-s", "--seconds", type=float, default=30)
    p.set_defaults(fn=cmd_record)
    sub.add_parser("protractor").set_defaults(fn=cmd_protractor)
    sub.add_parser("ruler", help="table mode accuracy: slide 10/20/30 cm along a ruler").set_defaults(fn=cmd_ruler)
    live_opts = argparse.ArgumentParser(add_help=False)
    p = live_opts
    p.add_argument("--renderer", choices=["auto", "gl", "mpl"], default="auto", help="gl = GPU window (default), mpl = matplotlib")
    p.add_argument("--hand-decimate", type=int, default=1,
                   help="filter + downsample the hand tracker's copy of the stream by this factor (default 1 = full rate)")
    p.add_argument("--duration", type=float, help="close automatically after this many seconds")
    p.add_argument("--report", help="write the timing report to this JSON file")
    p.add_argument("--fingers", choices=list(fingerlib.SOURCES), default="keys")
    p.add_argument("--finger-model", help="for --fingers trained: which app/models/*.joblib (default: newest)")
    p.add_argument("--finger-mode", choices=["pulse", "integrate", "position"], default="pulse",
                   help="for --fingers trained: pulse = moving finger bends then relaxes (which finger); "
                        "integrate = adds up the old curl estimate (drifts badly); position = experimental curl network "
                        "for all five fingers (experiments/14_stage3; shows less movement than real)")
    p.add_argument("--finger-confidence", type=float, default=0.0,
                   help="for --fingers trained: only report a finger when the model is more sure than this (0 = off). "
                        "About 0.6 or 0.7 for the extra-trees model: fewer false fingers when only the hand moves, more "
                        "real movements missed (experiments/10_hand_data)")
    p.add_argument("--log", help="also save the raw samples to this CSV")
    p.add_argument("--no-calibrate", action="store_true",
                   help="for --fingers trained: don't start the per-wearing finger calibration (k starts it any time)")
    p.add_argument("--calibrate", action="store_true", help="start the finger calibration even with --port fake / replay")
    p.add_argument("--left", action="store_true", help="draw a left hand")
    p.add_argument("--mount", choices=list(MOUNTS), default="auto", help="how the board sits on the hand (key m cycles)")
    p.add_argument("--position", action="store_true", help="start with position shown (key t toggles; default: orientation only)")
    p.add_argument("--spring", type=float, default=1.0, help="seconds for the position to ease back to the origin")
    p.add_argument("--free-position", action="store_true", help="no easing back: raw double-integrated position (drifts away)")
    p.add_argument("--extent", type=float, help="half-size of the 3D view in meters (default 0.15, table 0.35)")
    p.add_argument("--table", action="store_true",
                   help="table mode: hand slides on a table in stop-move-stop pieces, each move is drift-corrected")
    p.add_argument("--points", nargs="?", type=int, const=4, default=0, choices=[4, 8],
                   help="workspace: 4 = corners on the table, 8 = a 3D box (5-8 straight above 1-4). Press Enter on each "
                        "point in order; afterwards stops near a point snap onto it, n snaps, the hand stays inside")
    p.add_argument("--size", help="real size in cm: 4 points = side 1-2 x side 2-3 (letter paper: 27.9x21.6); "
                                  "8 points = 1-2 x 2-3 x height (e.g. 30x20x15). Also fixes the scale")
    p.add_argument("--frames", type=int, default=0, help=argparse.SUPPRESS)  # headless test
    p.add_argument("--save", help=argparse.SUPPRESS)
    p.add_argument("--test-keys", help=argparse.SUPPRESS)  # headless test: "frame:key,frame:key"
    sub.add_parser("live", parents=[live_opts], help="the 3D hand").set_defaults(fn=cmd_live)
    p = sub.add_parser("bench", parents=[live_opts], help="run the live view for a while and report pipeline timing")
    p.add_argument("-s", "--seconds", type=float, default=20)
    p.set_defaults(fn=cmd_bench)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
