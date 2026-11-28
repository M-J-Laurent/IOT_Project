#!/usr/bin/env python3
"""GloveSense combined app: hand tracking (testing/handMotion) + fingers (testing/fingerMotion) from ONE board.

The board runs the fingerMotion firmware. Run everything from this app/ folder:

  python glovesense.py check                         is the board talking? are the numbers sane?
  python glovesense.py latency                       USB round trip           -> results/latency.json
  python glovesense.py record -o still.csv -s 120    raw samples in the hand tracker's CSV format (for its analyze)
  python glovesense.py protractor                    guided 0 / 45 / 90 deg accuracy test -> results/protractor.md
  python glovesense.py live                          3D hand: hand from the IMU, fingers from the keyboard (fake)
  python glovesense.py live --fingers detect         ... fingers: live finger-motion detector
  python glovesense.py live --fingers model          ... fingers: the trained model (testing/fingerMotion/live.py)

Add --port fake to try anything without the board. Results go to app/results/.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import threading
import time
from pathlib import Path

import numpy as np

from glove import Glove
import fingers as fingerlib
import hand_tracker as ht  # testing/handMotion/hand_tracker.py (on sys.path via glove.py)

RESULTS = Path(__file__).resolve().parent / "results"


def connect(a) -> Glove:
    # record defaults to 104/s: matches the hand tracker's analysis (and the slides' 100 Hz); everything else 416/s
    rate = a.rate or (104 if a.cmd == "record" else 416)
    g = Glove(a.port, rate, 4, a.gyro_dps)
    print(f"Connected: {g.describe()}")
    return g


def make_tracker(fs: float, one_way_s: float = 0.003) -> ht.Tracker:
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


# ============================================================ shared: tracker fed by a reader thread
class Feed:
    """Reads the glove in a background thread and feeds the hand tracker, the finger source and a short history."""

    def __init__(self, g: Glove, tracker: ht.Tracker, hist_s: float = 0.5, on_block=None, log=None, spring_s=0.0):
        self.g, self.tracker, self.on_block, self.log = g, tracker, on_block, log
        self.spring_s = spring_s  # >0: pull the position back to the origin with this time constant (s)
        self.hist = collections.deque(maxlen=max(2, int(hist_s * g.fs)))
        self.lock = threading.Lock()
        self.running = True
        self.t_start = time.perf_counter()
        self.th = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.g.start()
        self.th.start()

    def _run(self):
        while self.running:
            block = self.g.read()
            if not block:
                continue
            tr = time.perf_counter()
            for s in block:
                self.tracker.update(s, tr)
                if self.log:
                    self.log.writerow([f"{tr - self.t_start:.6f}", *s])
            if self.spring_s > 0:  # double-integrated position runs away within seconds; ease it back to the origin
                with self.tracker.lock:
                    k = math.exp(-len(block) / self.g.fs / self.spring_s)
                    self.tracker.p = self.tracker.p * k
                    self.tracker.v = self.tracker.v * k
            arr = np.array([s[2:8] for s in block], float)
            with self.lock:
                self.hist.extend(arr)
            if self.on_block:
                self.on_block(arr)

    def window(self):
        with self.lock:
            return np.array(self.hist) if self.hist else None

    def stop(self):
        self.running = False
        self.th.join(timeout=1)
        self.g.close()


def quat_angle_deg(q1, q2) -> float:
    d = abs(sum(x * y for x, y in zip(q1, q2)))
    return math.degrees(2 * math.acos(min(1.0, d)))


# ============================================================ protractor
def cmd_protractor(a):
    g = connect(a)
    tracker = make_tracker(g.fs)
    feed = Feed(g, tracker, hist_s=1.0)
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


# ============================================================ live 3D hand
# Hand model in the BOARD's frame (meters): the board sits on the back of the hand, +Y = toward the fingers
# (the board's long axis), +Z = out of the back of the hand, so fingers curl toward -Z.
PALM = (0.045, 0.05, 0.012)  # half sizes x, y, z
FINGER_GEOM = {  # base point, direction in the XY plane, segment lengths
    "thumb": ((0.045, -0.015, -0.01), (0.6, 0.8), (0.04, 0.032, 0.028)),
    "index": ((0.032, 0.05, 0.0), (0.05, 1.0), (0.045, 0.028, 0.02)),
    "middle": ((0.011, 0.05, 0.0), (0.0, 1.0), (0.05, 0.03, 0.022)),
    "ring": ((-0.011, 0.05, 0.0), (-0.03, 1.0), (0.047, 0.028, 0.02)),
    "pinky": ((-0.032, 0.05, 0.0), (-0.08, 1.0), (0.038, 0.022, 0.018)),
}


# How the board sits on the hand = a rotation that maps the hand model's axes into the board's axes.
# "auto" works it out at every (re)calibration: the arm hangs down, so gravity tells which way the fingers point
# within the board's plane. Lying flat face-up this board reads gravity on -Z, so its Z axis points INTO the hand;
# "auto-facedown" is for a board mounted the other way up. The fixed ones are fallbacks.
MOUNTS = {
    "auto": None,
    "auto-facedown": None,
    # metal side up, USB toward the wrist (measured from Gavin's arm-hanging calibration: fingers along board -X)
    "usb-to-wrist": np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]),
    "flipped": np.diag([-1.0, 1.0, -1.0]),
    "normal": np.eye(3),
    "reversed": np.diag([-1.0, -1.0, 1.0]),
    "reversed-flipped": np.diag([1.0, -1.0, -1.0]),
}


def auto_mount(acc_mean, facedown: bool = False):
    """Hand axes in board coordinates from the accel reading with the arm hanging still (fingers pointing down).
    Returns None if the board isn't roughly vertical (then the arm wasn't hanging)."""
    up = np.asarray(acc_mean, float) / np.linalg.norm(acc_mean)
    fingers = -up
    fingers[2] = 0.0                       # the fingers lie in the board's plane
    if np.linalg.norm(fingers) < 0.5:
        return None
    yh = fingers / np.linalg.norm(fingers)
    zh = np.array([0.0, 0.0, 1.0 if facedown else -1.0])  # out of the back of the hand
    return np.column_stack([np.cross(yh, zh), yh, zh])


def finger_points(name: str, pos: float, mirror: float) -> np.ndarray:
    """4 joint points of one finger. pos 1 = straight (slightly bent back), 0.5 = relaxed, 0 = fully curled."""
    base, d, lens = FINGER_GEOM[name]
    base = np.array(base) * [mirror, 1, 1]
    d = np.array([d[0] * mirror, d[1], 0.0])
    d /= np.linalg.norm(d)
    bend_dir = np.array([0, 0, -1.0])
    if name == "thumb":  # the thumb curls across the palm
        bend_dir = np.array([-0.8 * mirror, 0, -0.6])
    bend_dir -= d * np.dot(bend_dir, d)
    bend_dir /= np.linalg.norm(bend_dir)
    joint = math.radians(80 - 85 * pos)  # per joint: 0 -> 80 deg, 0.5 -> 37 deg, 1 -> -5 deg
    pts, p, phi = [base], base.copy(), 0.0
    for L in lens:
        phi += joint
        p = p + L * (math.cos(phi) * d + math.sin(phi) * bend_dir)
        pts.append(p)
    return np.array(pts)


def cmd_live(a):
    import matplotlib
    if a.frames:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    for k in list(plt.rcParams):
        if k.startswith("keymap.") and k != "keymap.quit":
            plt.rcParams[k] = []

    g = connect(a)
    one_way = float(g.ping_ms(20).min()) / 2000.0
    print(f"USB one-way ~{one_way * 1000:.1f} ms")
    tracker = make_tracker(g.fs, one_way)
    if a.fingers == "trained":
        src = fingerlib.ModelFingers(g.fs, "trained", mode=a.finger_mode, path=a.finger_model)
    else:
        src = fingerlib.SOURCES[a.fingers](g.fs)
    print(f"Fingers: {src.name}")
    logf = logger = None
    if a.log:
        logf = open(a.log, "w", newline="")
        logger = csv.writer(logf)
        logger.writerow(ht.CSV_HEADER)
    feed = Feed(g, tracker, hist_s=max(0.5, src.window_s), on_block=getattr(src, "feed", None), log=logger,
                spring_s=0.0 if a.free_position else a.spring)
    mirror = 1.0 if a.left else -1.0       # model's +X is the thumb side of a LEFT hand
    mount = {"name": a.mount, "M": MOUNTS.get(a.mount) if MOUNTS.get(a.mount) is not None else MOUNTS["usb-to-wrist"],
             "seen": None}

    def refresh_auto():
        if not mount["name"].startswith("auto"):
            mount["M"] = MOUNTS[mount["name"]]
            return
        w = feed.window()
        if w is not None and len(w) > 10:
            M = auto_mount(w[:, :3].mean(0), mount["name"] == "auto-facedown")
            if M is not None:
                mount["M"] = M
            # else: hand was flat (e.g. resting on the table) - gravity can't tell the finger direction, so keep the
            # current one (default: metal side up, USB toward the wrist)

    # ---- scene
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(projection="3d")
    L = a.extent
    ax.set_xlim(-L, L)
    ax.set_ylim(-L, L)
    ax.set_zlim(-L, L)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z up (m)")
    ax.set_title("GloveSense" + ("  [FAKE SENSOR]" if g.fake else ""))
    ax.scatter([0], [0], [0], color="k", s=20)
    hx, hy, hz = PALM
    corners = np.array([[sx * hx, sy * hy, sz * hz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    faces = [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]]
    palm = Poly3DCollection([corners[f] for f in faces], facecolor="tab:cyan", edgecolor="k", alpha=0.6)
    ax.add_collection3d(palm)
    finger_lines = [ax.plot([], [], [], "o-", color="tab:blue", lw=4, ms=3)[0] for _ in fingerlib.FINGERS]
    trail_line, = ax.plot([], [], [], color="tab:orange", lw=1, alpha=0.6)
    info = fig.text(0.02, 0.02, "", family="monospace", fontsize=9, va="bottom")
    keys = "[space] re-center at rest   [t] position on/off   [q] quit"
    if a.fingers == "keys":
        keys += "\n[1-5] curl thumb..pinky   [o] open   [f] fist   [r] rest"
    keys += "\n[m] hand drawn wrong way round? press m until it matches your hand"
    fig.text(0.02, 0.97, keys, fontsize=9, va="top")

    show_pos = {"on": a.position}
    lat, all_lat = collections.deque(maxlen=600), []
    pending = {"sample_host": None}
    frames = collections.deque(maxlen=60)
    last = {"t": time.perf_counter()}

    def on_key(evt):
        if evt.key == " ":
            tracker.recenter()
            if hasattr(src, "reset"):
                src.reset()
        elif evt.key == "m":
            names = list(MOUNTS)
            mount["name"] = names[(names.index(mount["name"]) + 1) % len(names)]
            refresh_auto()
            print(f"mount: {mount['name']}   (start with: python glovesense.py live --mount {mount['name']})")
        elif evt.key == "t":
            show_pos["on"] = not show_pos["on"]
        elif evt.key and hasattr(src, "key"):
            src.key(evt.key)

    def on_draw(evt):
        sh = pending["sample_host"]
        if sh is not None:
            age = (time.perf_counter() - sh) * 1000
            if 0 < age < 2000:
                lat.append(age)
                all_lat.append(age)

    def update(_):
        now = time.perf_counter()
        dt, last["t"] = now - last["t"], now
        s = tracker.snapshot()
        frames.append(now)
        R = ht.quat_to_R(s["q"])
        c = s["p"] if show_pos["on"] else np.zeros(3)
        if s["recenter_time"] != mount["seen"] and s["state"] == "tracking":   # just (re)calibrated: arm is hanging still
            mount["seen"] = s["recenter_time"]
            refresh_auto()
        RM = R @ mount["M"]
        palm.set_verts([(corners[f] @ RM.T + c) for f in faces])
        pos = src.positions(feed.window() if src.window_s else None, dt)
        moving = getattr(src, "on", False)
        per_finger = getattr(src, "active", None)
        for j, (name, ln) in enumerate(zip(fingerlib.FINGERS, finger_lines)):
            pts = finger_points(name, pos[j], mirror) @ RM.T + c
            ln.set_data_3d(pts[:, 0], pts[:, 1], pts[:, 2])
            lit = per_finger[j] if per_finger is not None else moving
            ln.set_color("tab:red" if lit else "tab:blue")
        tr = s["trail"]
        if show_pos["on"] and tr is not None:
            trail_line.set_data_3d(tr[:, 0], tr[:, 1], tr[:, 2])
        else:
            trail_line.set_data_3d([], [], [])
        pending["sample_host"] = s["sample_host"]
        r_, p_, y_ = ht.quat_to_euler_deg(s["q"])
        fps = (len(frames) - 1) / (frames[-1] - frames[0]) if len(frames) > 2 else 0
        since = now - s["recenter_time"] if s["recenter_time"] else 0
        med = np.median(lat) if lat else float("nan")
        p95 = np.percentile(lat, 95) if lat else float("nan")
        est = 500 / g.fs + med + 8.3
        state = s["state"].upper() + ("  (at rest -> velocity zeroed)" if s["stationary"] and s["state"] == "tracking" else "")
        info.set_text(
            f"{state}\n{s['msg']}\n"
            f"roll {r_:+6.1f}  pitch {p_:+6.1f}  yaw {y_:+6.1f} deg   |position| {np.linalg.norm(s['p']) * 100:5.1f} cm ({'shown' if show_pos['on'] else 'hidden, press t'})\n"
            f"mount: {mount['name']}   fingers ({src.name}): " + "  ".join(f"{n[:2]} {v:.2f}" for n, v in zip(fingerlib.FINGERS, pos)) + "\n"
            f"{src.status()}\n"
            f"time since re-center: {since:5.0f} s\n"
            f"sample->frame latency: median {med:5.1f} ms, p95 {p95:5.1f} ms ({fps:4.1f} fps)   "
            f"est. motion->photon ~{est:5.1f} ms")
        return [palm, *finger_lines, trail_line, info]

    fig.canvas.mpl_connect("key_press_event", on_key)
    fig.canvas.mpl_connect("draw_event", on_draw)
    feed.start()
    try:
        if a.frames:  # headless test: run N frames, save a picture
            for i in range(a.frames):
                time.sleep(0.03)
                update(i)
                fig.canvas.draw()
            fig.savefig(a.save or str(RESULTS / "live_snapshot.png"), dpi=90)
        else:
            anim = FuncAnimation(fig, update, interval=16, blit=False, cache_frame_data=False)  # noqa: F841
            plt.show()
    finally:
        feed.stop()
        if logf:
            logf.close()
            print(f"Logged samples -> {a.log}")
        if all_lat and not a.frames:
            arr = np.array(all_lat[50:] or all_lat)
            res = dict(sample_to_frame_median_ms=float(np.median(arr)), sample_to_frame_p95_ms=float(np.percentile(arr, 95)),
                       one_way_usb_ms=one_way * 1000, frames=len(arr), simulated=bool(g.fake), rate_hz=g.fs)
            RESULTS.mkdir(exist_ok=True)
            (RESULTS / "live_latency.json").write_text(json.dumps(res, indent=2))
            print(f"sample->frame latency: median {res['sample_to_frame_median_ms']:.1f} ms, "
                  f"p95 {res['sample_to_frame_p95_ms']:.1f} ms  -> results/live_latency.json")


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
    p = sub.add_parser("live")
    p.add_argument("--fingers", choices=list(fingerlib.SOURCES), default="keys")
    p.add_argument("--finger-model", help="for --fingers trained: which app/models/*.joblib (default: newest)")
    p.add_argument("--finger-mode", choices=["pulse", "integrate"], default="pulse",
                   help="for --fingers trained: pulse = moving finger bends then relaxes (which finger); "
                        "integrate = holds the curl amount (needs a model trained on webcam labels)")
    p.add_argument("--log", help="also save the raw samples to this CSV")
    p.add_argument("--left", action="store_true", help="draw a left hand")
    p.add_argument("--mount", choices=list(MOUNTS), default="auto", help="how the board sits on the hand (key m cycles)")
    p.add_argument("--position", action="store_true", help="start with position shown (key t toggles; default: orientation only)")
    p.add_argument("--spring", type=float, default=1.0, help="seconds for the position to ease back to the origin")
    p.add_argument("--free-position", action="store_true", help="no easing back: raw double-integrated position (drifts away)")
    p.add_argument("--extent", type=float, default=0.15, help="half-size of the 3D view in meters")
    p.add_argument("--frames", type=int, default=0, help=argparse.SUPPRESS)  # headless test
    p.add_argument("--save", help=argparse.SUPPRESS)
    p.set_defaults(fn=cmd_live)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
