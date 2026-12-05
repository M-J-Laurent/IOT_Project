#!/usr/bin/env python
"""Record labelled IMU data from the XIAO MG24.

  python record.py ports
  python record.py one --subject jay --fingers index --path 50-0-50 --reps 10 --speed med
  python record.py session single --subject jay            # guided playlist (resumable)
  python record.py list

Add `--port fake` to try everything without hardware.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import shutil
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

import cam as camlib
import labels
import protocols
import quality
import sync
from dataio import Recording
from device import open_device
from labels import FINGERS, POST_REST_S, PRE_REST_S, SPEEDS, Spec, Timeline

DATA = Path(__file__).parent / "data"
COLUMNS = ["phase", "t_s", "seq", "aX", "aY", "aZ", "gX", "gY", "gZ", "cue", *FINGERS]
CAM_COLUMNS = [*(f"cam_{f}" for f in FINGERS), "cam_ok"]  # appended when recording with --cam


# ----------------------------------------------------------------------------- helpers
def beep(freq: int, ms: int = 40):
    try:
        import winsound

        winsound.Beep(freq, ms)
    except Exception:
        print("\a", end="", flush=True)


def sleep_until(t: float):
    while (d := t - time.perf_counter()) > 0:
        time.sleep(d if d < 0.002 else d / 2)


def describe(spec: Spec) -> str:
    seg = SPEEDS[spec.speed]
    lines = [f"  {spec.stem()}   [tag: {spec.tag}]"]
    if spec.fingers:
        for f in FINGERS:
            if f in spec.fingers:
                pts = " -> ".join(f"{v:g}" for v in labels.parse_path(spec.fingers[f]))
                lines.append(f"  {f:<7} {pts}   (0 curled, 0.5 rest, 1 open)")
        lines.append(f"  {spec.reps} reps, {seg:g}s between beeps (one beep per position). Start AND end at rest (0.5).")
    elif spec.gesture != "none":
        lines.append(f"  gesture '{spec.gesture}' x{spec.reps}, one every {2 * seg:g}s (on the high beep). Fingers otherwise at rest.")
    elif spec.hand == "still":
        lines.append(f"  hold the hand completely still for ~{2 * seg * spec.reps:g}s (no beeps).")
    else:
        lines.append(f"  hand motion '{spec.hand}' x{spec.reps}, one every {2 * seg:g}s (on the high beep). Fingers stay at rest.")
    if spec.fingers and spec.hand not in ("none", "still"):
        lines.append(f"  AND move the hand: '{spec.hand}' continuously while the fingers do their thing.")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- capture
def capture(dev, cfg, spec: Spec, cam=None) -> dict:
    tl = Timeline(spec)
    rows: list[tuple] = []
    arrivals: list[tuple[float, int]] = []  # (PC time a block arrived, index of its newest sample in rows)
    state = {"run": True}

    def reader():
        while state["run"]:
            block = dev.read_samples()
            if block:
                rows.extend(block)
                arrivals.append((time.perf_counter(), len(rows) - 1))

    if cam:
        cam.begin_log()
    dev.start()
    th = threading.Thread(target=reader, daemon=True)
    th.start()
    t0 = time.perf_counter()
    tm = t0 + PRE_REST_S
    if hasattr(cam, "follow"):  # fake camera follows the nominal trajectory
        cam.follow = lambda ht: tl.nominal(np.array([ht - tm]))[0]
    try:
        print(f"  rest... (keep still, fingers at 0.5)")
        for k in range(1, int(PRE_REST_S)):
            sleep_until(t0 + k)
            if tl.audible:
                beep(600)
        sleep_until(tm)
        if hasattr(dev, "moving"):
            dev.moving = spec.kind != "rest"
        for i, tt in enumerate(tl.tick_times):
            sleep_until(tm + tt)
            if tl.audible:
                beep(1200 if tl.accent[i] else 800)
            tgt = "  ".join(f"{f}={tl.wps[f][i]:g}" for f in tl.wps) or f"{i}/{tl.n - 1}"
            print(f"\r  [{i:>3}/{tl.n - 1}] {tgt:<60}", end="", flush=True)
        if hasattr(dev, "moving"):
            dev.moving = False
        print("\n  rest (hold still)...")
        sleep_until(tm + tl.duration + POST_REST_S)
    finally:
        state["run"] = False
        th.join(2)
        dev.stop()
    cam_log = cam.end_log() if cam else None
    return finalize(rows, arrivals, spec, cfg, tl, cam_log, tm, cam.calib if cam else None)


def board_to_pc_offset(t: np.ndarray, arrivals) -> float:
    """PC time = board time + offset. Samples reach the PC late and in blocks (about 4 KB, every ~0.2 s over this USB
    bridge), so WHEN a sample arrives says little about when it was measured. The newest sample of the promptest block
    waited least, so the smallest (arrival - board time) is the best estimate of the clock offset."""
    return min(host - t[i] for host, i in arrivals)


def finalize(rows, arrivals, spec: Spec, cfg, tl: Timeline, cam_log=None, tm=0.0, calib=None) -> dict:
    if len(rows) < 50:
        raise RuntimeError(f"only {len(rows)} samples received - check the connection")
    arr = np.array(rows, dtype=np.int64)
    seq, t_us = arr[:, 0], arr[:, 1]
    t = ((t_us - t_us[0]) & 0xFFFFFFFF) / 1e6
    acc = arr[:, 2:5] * cfg.accel_g_per_lsb
    gyr = arr[:, 5:8] * cfg.gyro_dps_per_lsb

    # phases come from the board's own sample times, placed on the PC clock that drives the beeps and the camera
    since_start = t + board_to_pc_offset(t, arrivals) - tm
    phase = np.where(since_start < 0, "REST", np.where(since_start < tl.duration, "MOVE", "END"))
    if not (phase == "MOVE").any():
        raise RuntimeError("no samples from the movement period - check the connection")
    t_move0 = float(t[0] - since_start[0])   # movement start in board time
    rel = since_start
    nominal = tl.nominal(rel)
    cue = np.zeros(len(t), dtype=int)
    idx = np.searchsorted(rel, tl.tick_times)
    for i, j in enumerate(idx):
        if j < len(t) and tl.audible:
            cue[j] = 2 if tl.accent[i] else 1

    dt = np.diff(t)
    rate = (len(t) - 1) / (t[-1] - t[0])
    stats = {
        "samples": int(len(t)),
        "effective_rate_hz": round(rate, 2),
        "late_samples": int((dt > 1.5 / cfg.rate_hz).sum()),
        "seq_gaps": int(np.clip(np.diff(seq) - 1, 0, None).sum()),
    }

    def act(x, m):
        return float(np.sqrt((np.diff(x[m], axis=0) ** 2).sum(axis=1).mean()))

    still, mov = phase == "REST", phase == "MOVE"
    stats["activity_ratio_accel"] = round(act(acc, mov) / max(act(acc, still), 1e-9), 1)
    stats["activity_ratio_gyro"] = round(act(gyr, mov) / max(act(gyr, still), 1e-9), 1)
    rec = dict(phase=phase, t=t, seq=seq, acc=acc, gyr=gyr, cue=cue, nominal=nominal,
               stats=stats, t_move0=t_move0, tl=tl, spec=spec, cfg=cfg)
    if cam_log:
        add_camera(rec, cam_log, tm, calib, rel)
    return rec


def add_camera(rec: dict, cam_log, tm: float, calib: dict, rel: np.ndarray):
    """Camera frames (host clock) -> positions on the IMU timeline; same zero (movement start) for both."""
    frames = [(c[0] - tm, bool(c[1]), c[-1]) for c in cam_log if isinstance(c[-1], dict)]
    if frames:
        rec["cam_video"] = frames
    ct = np.array([c[0] for c in cam_log]) - tm
    valid = np.array([c[1] for c in cam_log], dtype=bool)
    ang = np.array([c[2] for c in cam_log])
    pos = camlib.angles_to_pos(ang, calib)
    stats = {"frames": len(ct), "valid_fraction": round(float(valid.mean()), 3),
             "fps": round((len(ct) - 1) / (ct[-1] - ct[0]), 1) if len(ct) > 1 else 0}
    rec["stats"]["cam"] = stats
    rec["cam_calib"] = calib
    if valid.sum() < 10:
        print("  WARNING: hand was (almost) never detected by the camera - no camera labels for this take")
        return
    tv, pv = ct[valid], pos[valid]
    rec["cam_pos"] = np.stack([np.interp(rel, tv, pv[:, j]) for j in range(5)], axis=1)
    i = np.clip(np.searchsorted(tv, rel), 1, len(tv) - 1)
    rec["cam_ok"] = (np.minimum(np.abs(rel - tv[i - 1]), np.abs(tv[i] - rel)) < 0.1).astype(int)
    if rec["spec"].fingers:
        # movement energy repeats every segment, so only lags within half a segment are unambiguous
        delay, corr = sync.estimate_cam_delay(rel, rec["acc"], rec["gyr"], tv, pv, rec["cfg"].rate_hz,
                                              max_lag=min(0.6, 0.45 * rec["tl"].seg))
        stats.update(delay_s=round(delay, 3), delay_corr=round(corr, 2))
    rec["cam_raw"] = (ct, valid, ang, pos)


def report(rec: dict, cfg):
    s = rec["stats"]
    print(f"  {s['samples']} samples @ {s['effective_rate_hz']} Hz (requested {cfg.rate_hz}); "
          f"late: {s['late_samples']}, lost lines: {s['seq_gaps']}")
    print(f"  movement vs rest activity: accel x{s['activity_ratio_accel']}, gyro x{s['activity_ratio_gyro']}")
    if "cam" in s:
        c = s["cam"]
        extra = f", camera delay vs IMU {c['delay_s'] * 1000:.0f} ms (corr {c['delay_corr']})" if "delay_s" in c else ""
        print(f"  camera: {c['fps']} fps, hand tracked in {c['valid_fraction']:.0%} of frames{extra}")
        if c["valid_fraction"] < 0.9:
            print("  WARNING: hand lost often - keep it fully in view and well lit")
    if s["effective_rate_hz"] < 0.95 * cfg.rate_hz or s["seq_gaps"] > 0:
        print("  WARNING: samples were lost / rate is low - lower --rate or check USB")
    if s["effective_rate_hz"] > 1.10 * cfg.rate_hz:
        print(f"  WARNING: measured rate is {s['effective_rate_hz'] / cfg.rate_hz - 1:.0%} ABOVE the sensor setting - "
              "rows are probably duplicated partial samples (a sensor's ODR is only accurate to a few percent)")
    if max(s["activity_ratio_accel"], s["activity_ratio_gyro"]) < 1.5 and rec["spec"].kind != "rest":
        print("  WARNING: barely any signal during the movement - sensor placement / sensitivity?")


def check_quality(rec: dict, cfg) -> dict:
    """Judge a take before it is kept: written to a temporary folder and loaded exactly as the analysis will load it."""
    with tempfile.TemporaryDirectory() as tmp:
        try:
            q = quality.assess(Recording(save(rec, cfg, Path(tmp), video=False)))
        except ValueError as e:
            q = dict(verdict="unusable", score=0, categories={}, reasons=[str(e)], metrics={})
    rec["quality"] = q
    print(quality.card(q))
    return q


def save(rec: dict, cfg, folder: Path | None = None, video: bool = True) -> Path:
    spec: Spec = rec["spec"]
    folder = folder or DATA / spec.subject / spec.tag
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    path = folder / spec.filename(stamp)
    has_cam = "cam_pos" in rec
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS + (CAM_COLUMNS if has_cam else []))
        for i in range(len(rec["t"])):
            row = [rec["phase"][i], f"{rec['t'][i]:.6f}", rec["seq"][i],
                   *(f"{v:.6f}" for v in rec["acc"][i]), *(f"{v:.4f}" for v in rec["gyr"][i]),
                   rec["cue"][i], *(f"{v:.4f}" for v in rec["nominal"][i])]
            if has_cam:
                row += [*(f"{v:.4f}" for v in rec["cam_pos"][i]), rec["cam_ok"][i]]
            w.writerow(row)
    if "cam_raw" in rec:  # native camera rate; t_rel_s is relative to movement start (= t_s - move_start_t_s)
        ct, valid, ang, pos = rec["cam_raw"]
        with path.with_suffix(".cam.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t_rel_s", "valid", *(f"ang_{x}" for x in FINGERS), *(f"pos_{x}" for x in FINGERS)])
            for k in range(len(ct)):
                w.writerow([f"{ct[k]:.4f}", int(valid[k]), *(f"{v:.1f}" for v in ang[k]), *(f"{v:.4f}" for v in pos[k])])
    meta = {
        "file": path.name,
        "spec": {**vars(spec), "kind": spec.kind},
        "sensor": vars(cfg),
        "units": {"aX/aY/aZ": "g", "gX/gY/gZ": "deg/s", "t_s": "seconds since first sample (device clock)",
                  "finger columns": "NOMINAL position 0..1 assuming you followed the metronome"},
        "phases": {"REST": f"{PRE_REST_S}s still baseline", "MOVE": "metronome-paced movement", "END": f"{POST_REST_S}s still tail"},
        "cam": "cam_<finger> = webcam-derived position (0 curled, 0.5 rest, 1 open) resampled to IMU time; cam_ok = 1 if a valid frame is within 100 ms. Raw frames in the .cam.csv. stats.cam.delay_s = estimated camera latency vs IMU (reported, not applied).",
        "cue": "0 none, 1 beep on a waypoint, 2 accent beep (start of a repetition)",
        "move_start_t_s": rec["t_move0"],
        "timing": "board",  # phases placed by board sample time; recordings without this field used arrival time
        "move_duration_s": rec["tl"].duration,
        "stats": rec["stats"],
        "cam_calib": rec.get("cam_calib"),  # the calibration these camera labels were made with
        "recorded_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "quality": rec.get("quality"),
    }
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    if video and rec.get("cam_video"):
        from video_io import save_video
        save_video(path, rec["cam_video"])
    return path


def already_recorded(spec: Spec) -> bool:
    """A take marked unusable doesn't count, so a resumed session asks for it again."""
    for p in (DATA / spec.subject / spec.tag).glob(spec.stem() + "_*.csv"):
        if p.name.endswith(".cam.csv"):
            continue
        js = p.with_suffix(".json")
        stored = json.loads(js.read_text()).get("quality") if js.exists() else None
        if not stored or stored["verdict"] != "unusable":
            return True
    return False


def ask_keep(q: dict, can_skip: bool) -> str:
    """'keep' | 'redo' | 'skip' | 'quit'. For an unusable take, just pressing Enter redoes it."""
    skip = ", s = skip this one" if can_skip else ""
    if q["verdict"] == "unusable":
        ans = input(f"Enter = redo (recommended), k = keep anyway (stays marked unusable){skip}, q = discard & quit: ")
        return {"k": "keep", "s": "skip" if can_skip else "redo", "q": "quit"}.get(ans.strip().lower(), "redo")
    ans = input(f"Enter = keep, r = redo{skip}, q = discard & quit: ")
    return {"r": "redo", "s": "skip" if can_skip else "keep", "q": "quit"}.get(ans.strip().lower(), "keep")


# ----------------------------------------------------------------------------- commands
def connect(args):
    dev = open_device(args.port, args.baud)
    cfg = dev.configure(args.rate, args.accel_g, args.gyro_dps)
    print(f"Sensor: {cfg.rate_hz} Hz, +-{cfg.accel_g} g, +-{cfg.gyro_dps} dps")
    return dev, cfg


def connect_cam(args, subject: str):
    """Open the webcam (if --cam) and attach this subject's curl calibration."""
    cam = camlib.open_cam(args.cam)
    if cam:
        cam.calib = camlib.load_calib(subject, DATA) or (camlib.FakeCam.FAKE_CALIB if args.cam == "fake" else None)
        problems = camlib.calib_problems(cam.calib) if cam.calib else ["no calibration file"]
        if problems:
            cam.stop()
            raise SystemExit(f"Camera calibration for '{subject}' is unusable:\n  " + "\n  ".join(problems)
                             + f"\nRun: python record.py --cam {args.cam} camcalib --subject {subject}")
        cam.mcp_sign = cam.calib.get("mcp_sign", 1.0)
        cam.save_video = getattr(args, "save_video", False)
        print("Camera ready - keep the hand fully in view while recording."
              + ("  Video is saved with each take (it shows you; stays on this computer)." if cam.save_video else ""))
    return cam


def cmd_camcalib(args):
    """Hold three poses so the camera's finger-curl angles can be mapped to 0 / 0.5 / 1."""
    cam = camlib.open_cam(args.cam or "0")
    try:
        if args.cam == "fake":
            calib = camlib.FakeCam.FAKE_CALIB
        else:
            poses = {
                "curl": "TIGHT FIST, fingers curled hard and the thumb wrapped across the fingers, not hidden behind them. (= 0)",
                "rest": "LIMP and relaxed, like your hand hanging at your side: fingers slightly curled, NOT held flat. "
                        "Rotate the forearm to show the camera without tensing the fingers. (= 0.5)",
                "open": "hand as OPEN as you can: every finger straight and spread wide, thumb pulled away from the palm, "
                        "and bend the fingers BACKWARDS at the knuckles as far as is comfortable. (= 1)",
            }
            raw = {}  # pose -> (rigid[5], mcp[5]) medians over the 2 s hold

            def grab(name):
                input(f"\nPose '{name}': {poses[name]}\nHold it still in front of the camera, then press Enter... ")
                cam.begin_log()
                time.sleep(2.0)
                log = [c for c in cam.end_log() if c[1]]
                if len(log) < 10:
                    print("  Hand not detected - improve lighting / framing and retry this pose")
                    return grab(name)
                raw[name] = (np.median([c[3] for c in log], axis=0), np.median([c[4] for c in log], axis=0))

            todo = ["curl", "rest", "open"]
            while True:
                for name in todo:
                    grab(name)
                # which sign of the signed knuckle angle means "flexion" depends on the hand: a fist flexes the knuckles
                sign = 1.0 if np.median(raw["curl"][1][1:]) > 0 else -1.0
                calib = {f: {p: float(raw[p][0][k] + sign * raw[p][1][k]) for p in raw} for k, f in enumerate(FINGERS)}
                problems = camlib.calib_problems(calib)
                if not problems:
                    break
                print("\nCalibration NOT usable yet:\n  " + "\n  ".join(problems))
                ans = input("Enter = redo rest + open, c = redo all three, f = save anyway with 'open' unobservable "
                            "where open ~ rest, q = quit without saving: ").strip().lower()
                if ans == "q":
                    raise SystemExit("Not saved.")
                if ans == "f":
                    dropped = camlib.drop_unresolved_open(calib)
                    problems = camlib.calib_problems(calib)
                    if not problems:
                        print(f"  open side of {', '.join(dropped)} will not be measured by the camera (never above 0.5).")
                        break
                    print("  Still unusable (rest vs fist too close):\n  " + "\n  ".join(problems))
                    todo = []
                else:
                    todo = ["curl", "rest", "open"] if ans == "c" else ["rest", "open"]
            calib["mcp_sign"] = sign
        out = DATA / args.subject
        out.mkdir(parents=True, exist_ok=True)
        (out / "cam_calib.json").write_text(json.dumps(calib, indent=2))
        print(f"Saved {out / 'cam_calib.json'}")
        for f in FINGERS:
            c = calib[f]
            o = "  n/a" if c["open"] is None else f"{c['open']:5.0f}"
            print(f"  {f:<7} open {o}  rest {c['rest']:5.0f}  curl {c['curl']:5.0f}  (curl score)")
    finally:
        cam.stop()


def cmd_camcheck(args):
    """Live readout of the calibrated camera positions: fist should read ~0, relaxed ~0.5, wide open ~1."""
    if not args.cam:
        raise SystemExit("Add --cam <index>, e.g.: python record.py --cam 0 camcheck --subject jay")
    cam = connect_cam(args, args.subject)
    print("Live positions (0 curled, 0.5 rest, 1 open) - Ctrl+C to stop. Try: fist, relax, open wide, one finger at a time.")
    end = time.time() + args.seconds if args.seconds else None
    try:
        while end is None or time.time() < end:
            _, valid, ang = cam.latest
            if valid:
                pos = camlib.angles_to_pos(ang, cam.calib)
                print("\r  " + "  ".join(f"{f[:3]} {p:4.2f}" for f, p in zip(FINGERS, pos)) + "   ", end="", flush=True)
            else:
                print("\r  (no hand detected)" + " " * 40, end="", flush=True)
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        print()
        cam.stop()


def cmd_bench(args):
    """Ask the firmware to time its own I2C reads, sensor output rate and serial writes, and explain the bottleneck."""
    dev = open_device(args.port, args.baud)
    if not hasattr(dev, "bench"):
        raise SystemExit("bench needs a real board (not --port fake)")
    cfg = dev.configure(args.rate, args.accel_g, args.gyro_dps)
    print(f"Requested {cfg.rate_hz} Hz at {args.baud} baud. Running the benchmark (~2 s)...")
    r = dev.bench()
    dev.close()
    odr = {1: 13, 2: 26, 3: 52, 4: 104, 5: 208, 6: 416, 7: 833, 8: 1660, 9: 3330, 10: 6660}
    set_xl, set_g = odr.get(r["ctrl1"] >> 4, 0), odr.get(r["ctrl2"] >> 4, 0)
    per_sample_us = r["i2c_us"] + r["serial_us"]
    print(f"\n  sensor rate registers : accel {set_xl} Hz, gyro {set_g} Hz   (CTRL1_XL={r['ctrl1']:#04x}, CTRL2_G={r['ctrl2']:#04x})")
    print(f"  samples/s the loop gets: {r['sensor_hz']}   (accel and gyro both ready; should be ~{cfg.rate_hz})")
    print(f"  status + data I2C reads: {r['i2c_us']} us")
    print(f"  sending one {r['line_bytes']}-byte line : {r['serial_us']} us  (a perfect {args.baud}-baud link needs ~{r['line_bytes'] * 10e6 / args.baud:.0f} us)")
    print(f"  => loop can do about  : {1e6 / per_sample_us:.0f} samples/s   (needs {cfg.rate_hz})")
    print("\nDiagnosis:")
    if set_xl != cfg.rate_hz or set_g != cfg.rate_hz:
        print(f"  * the sensor's rate registers do NOT say {cfg.rate_hz} Hz - the CFG register write did not take effect.")
    if r["sensor_hz"] < 0.9 * cfg.rate_hz:
        print(f"  * only {r['sensor_hz']} samples/s with both ready flags while polling I2C alone (no serial output): the bus "
              f"({r['i2c_us']} us per sample) or the sensor is the limit.")
    if r["sensor_hz"] > 1.1 * cfg.rate_hz:
        print(f"  * {r['sensor_hz']} samples/s is MORE than the {cfg.rate_hz} Hz the sensor is set to: the loop is counting one "
              "sample more than once.")
    if r["i2c_us"] > 1000:
        print(f"  * status + data reads take {r['i2c_us']} us: the bus is probably still at ~100 kHz (400 kHz should give ~450 us).")
    if 1e6 / per_sample_us < 1.1 * cfg.rate_hz:
        slow = "serial output" if r["serial_us"] > r["i2c_us"] else "I2C"
        print(f"  * the loop is too slow for {cfg.rate_hz} Hz; the biggest cost is {slow}.")
    if r["sensor_hz"] >= 0.9 * cfg.rate_hz and 1e6 / per_sample_us >= 1.1 * cfg.rate_hz and set_xl == cfg.rate_hz:
        print("  * nothing obvious here: sensor, I2C and serial are all fast enough on paper.")


def cmd_cams(args):
    print("Probing cameras (each working one shows a labelled preview for a few seconds)...")
    found = camlib.probe_cameras(args.max_index, args.seconds, not args.no_preview)
    if found:
        print(f"\nWorking indices: {found}. Pick the one that showed your webcam and set CAM=<index> in scripts\\config.cmd "
              f"(or pass --cam <index>).")
    else:
        print("\nNo camera found.")


def cmd_ports(_):
    from serial.tools import list_ports

    for p in list_ports.comports():
        print(f"{p.device}: {p.description}  (vid={p.vid and hex(p.vid)})")


def cmd_one(args):
    fingers = labels.parse_fingers(args.fingers, args.path)
    spec = Spec(args.subject, fingers, args.reps, args.speed, args.hand, args.gesture, args.tag or "main", args.notes)
    dev, cfg = connect(args)
    cam = connect_cam(args, spec.subject)
    try:
        while True:
            print("\n" + describe(spec))
            if not args.yes:
                input("Enter = start (relax hand at rest first)... ")
            rec = capture(dev, cfg, spec, cam)
            report(rec, cfg)
            q = check_quality(rec, cfg)
            choice = "keep" if args.yes else ask_keep(q, can_skip=False)
            if choice == "keep":
                print("  saved:", save(rec, cfg))
            if choice != "redo":
                return
    finally:
        dev.close()
        if cam:
            cam.stop()


def cmd_session(args):
    speeds = args.speeds.split(",")
    specs = protocols.build(args.protocol, args.subject, speeds, args.reps, args.tag)
    todo = [s for s in specs if not already_recorded(s)]
    print(f"Protocol '{args.protocol}': {len(specs)} recordings, {len(specs) - len(todo)} already done, {len(todo)} to go.")
    if not todo:
        return
    dev, cfg = connect(args)
    cam = connect_cam(args, args.subject)
    try:
        i = 0
        while i < len(todo):
            spec = todo[i]
            print(f"\n=== [{i + 1}/{len(todo)}] ===\n" + describe(spec))
            ans = input("Enter = start, s = skip, q = quit: ").strip().lower()
            if ans == "q":
                break
            if ans == "s":
                i += 1
                continue
            try:
                rec = capture(dev, cfg, spec, cam)
            except KeyboardInterrupt:
                print("\n  aborted, not saved")
                continue
            report(rec, cfg)
            choice = ask_keep(check_quality(rec, cfg), can_skip=True)
            if choice == "redo":
                continue
            if choice == "quit":
                break
            if choice == "keep":
                print("  saved:", save(rec, cfg))
            i += 1
    finally:
        dev.close()
        if cam:
            cam.stop()


def cmd_list(_):
    if not DATA.exists():
        print("no data yet")
        return
    for sub in sorted(p for p in DATA.iterdir() if p.is_dir()):
        for tag in sorted(p for p in sub.iterdir() if p.is_dir()):
            files = [p for p in tag.glob("*.csv") if not p.name.endswith(".cam.csv")]
            print(f"{sub.name}/{tag.name}: {len(files)} recordings")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default="auto", help="auto | COMx | fake")
    ap.add_argument("--rate", type=int, default=104, help="sensor ODR in Hz (13 26 52 104 208 416 833 1660 ...); "
                    "115200 baud carries ~230 samples/s, so go above 104 only with a faster --baud (and matching firmware BAUD)")
    ap.add_argument("--baud", type=int, default=115200, help="serial baud; must equal BAUD in the firmware")
    ap.add_argument("--accel-g", type=int, default=4, choices=[2, 4, 8, 16])
    # 1000 = same as the app; 500 clipped on fast wrist rotations (hand takes), see experiments/README.md
    ap.add_argument("--gyro-dps", type=int, default=1000, choices=[125, 245, 500, 1000, 2000])
    ap.add_argument("--cam", help="webcam index (0, 1, ...) or 'fake': record camera ground truth alongside the IMU")
    ap.add_argument("--save-video", action="store_true",
                    help="with --cam: also save the camera frames and hand landmarks of each take (video_io.py)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("ports").set_defaults(fn=cmd_ports)
    sub.add_parser("list").set_defaults(fn=cmd_list)
    sub.add_parser("bench", help="time the board's I2C / sensor / serial speed and say what limits the sample rate").set_defaults(fn=cmd_bench)
    cs = sub.add_parser("cams", help="find which camera index is your webcam (shows a labelled preview of each)")
    cs.add_argument("--max-index", type=int, default=6)
    cs.add_argument("--seconds", type=float, default=2.5, help="preview time per camera")
    cs.add_argument("--no-preview", action="store_true")
    cs.set_defaults(fn=cmd_cams)
    cc = sub.add_parser("camcalib", help="per-subject webcam calibration (rest / fist / open hand poses)")
    cc.add_argument("--subject", required=True)
    cc.set_defaults(fn=cmd_camcalib)
    ck = sub.add_parser("camcheck", help="live view of calibrated camera positions to verify a calibration")
    ck.add_argument("--subject", required=True)
    ck.add_argument("--seconds", type=float, default=0, help="stop after N seconds (default: run until Ctrl+C)")
    ck.set_defaults(fn=cmd_camcheck)

    o = sub.add_parser("one", help="record a single labelled set")
    o.add_argument("--subject", required=True)
    o.add_argument("--fingers", default="none", help="index | index+middle | all | none | index@50-0-50+middle@50-100-50")
    o.add_argument("--path", default="50-0-50", help="loop of positions in percent, e.g. 50-0-50, 50-100-50, 0-100-0")
    o.add_argument("--reps", type=int, default=10)
    o.add_argument("--speed", default="med", choices=list(SPEEDS))
    o.add_argument("--hand", default="none", help="none | still | wrist-flex | wrist-rotate | arm-swing | translate | walk | ...")
    o.add_argument("--gesture", default="none", help="none | snap | clap | ...")
    o.add_argument("--tag", help="set/session folder, default 'main' (use 'calib' for calibration data)")
    o.add_argument("--notes", default="")
    o.add_argument("--yes", action="store_true", help="no prompts")
    o.set_defaults(fn=cmd_one)

    s = sub.add_parser("session", help="guided, resumable playlist: " + ", ".join(protocols.PROTOCOL_NAMES))
    s.add_argument("protocol", choices=protocols.PROTOCOL_NAMES)
    s.add_argument("--subject", required=True)
    s.add_argument("--speeds", default="slow,med,fast")
    s.add_argument("--reps", type=int, default=10)
    s.add_argument("--tag", help="override the set/session tag (default: main, or calib for the calib protocol)")
    s.set_defaults(fn=cmd_session)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
