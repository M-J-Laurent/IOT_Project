#!/usr/bin/env python3
"""Live finger test, scored with the webcam: what did your fingers really do, and what did the models say?

  python camera_eval.py run --cam 0                 a guided ~2 minute test (board + webcam), then the scores
  python camera_eval.py score <run folder>          score a saved run again, e.g. with other models
  python camera_eval.py run --port fake --cam fake  try it without any hardware

During the run the camera window shows what to do, what the CAMERA sees moving and what the live MODEL says. When an
instruction ends, the answer shown for it is the one picked MOST OFTEN during it, not the last instant. The raw
sensor and camera data are saved (app/eval_runs/, gitignored), and afterwards every model/setting is replayed over the
SAME movements through the app's real live predictor, so the comparison between them is fair.

Scored two ways, because moving one finger often drags its neighbours along:
  asked   did the model name the finger you were asked to move?
  camera  how well does the set of fingers it named match the fingers the camera saw moving?
The camera is a referee that can be wrong too (hidden fingers, a turned hand): the report shows what it claimed while you
were still and while only the hand moved, so you can judge how far to trust it.

Needs the camera libraries: run it with testing/fingerMotion/.venv (scripts\\6_camera_eval.cmd on Windows).
These runs are for TESTING. Don't train on them.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import warnings
from collections import Counter, deque
from pathlib import Path

import numpy as np

import glove  # noqa: F401  (puts testing/fingerMotion on the import path)
import cam as camlib
import record
from dataio import DATA, Recording, load_all
from device import open_device
from finger_live import MODELS, FingerPredictor
from labels import FINGERS, Spec

HERE = Path(__file__).resolve().parent
RUNS = HERE / "eval_runs"
PRE_S, POST_S = 5.0, 1.0       # still start (the model and the camera both learn "rest" from it), short tail
SKIP_START_S, SKIP_END_S = 1.2, 0.3   # not scored at the edges of each instruction: reaction time
SHORT = ("thumb", "index", "middle", "ring", "pinky")


# ----------------------------------------------------------------------------- the script
def make_script(seed: int, scale: float = 1.0) -> list[dict]:
    """The instructions, in order: kind = finger | all | still | hand | finger+hand."""
    order = list(np.random.default_rng(seed).permutation(5))
    steps = []

    def add(kind, seconds, say, asked=()):
        steps.append(dict(kind=kind, say=say, asked=list(asked), seconds=round(seconds * scale, 2)))

    def relax():
        add("relax", 3, "relax - hold still")

    for j in order:
        add("finger", 9, f"move ONLY your {SHORT[j].upper()} finger", [SHORT[j]])
        relax()
    add("all", 8, "move ALL fingers together", SHORT)
    relax()
    add("still", 12, "keep everything STILL")
    add("hand", 15, "move your HAND only, fingers still (stay in view)")
    relax()
    add("finger+hand", 12, "move your INDEX finger AND your hand (stay in view)", ["index"])
    t = 0.0
    for s in steps:
        s["t0"], t = t, t + s["seconds"]
        s["t1"] = t
    return steps


class ScriptTimeline:
    """What record.finalize() needs from a metronome timeline."""

    def __init__(self, duration: float):
        self.duration, self.tick_times, self.audible, self.seg = duration, np.zeros(0), False, 0.5

    def nominal(self, rel):
        return np.full((len(rel), 5), 0.5)


def names(mask) -> str:
    on = [f for f, m in zip(SHORT, mask) if m]
    return "+".join(on) if on else "-"


def most_picked(labels) -> str:
    """The set of fingers named most often during an instruction, with its share of the time. If that is "nothing", the
    most frequent real answer is added, so an occasional detection isn't invisible."""
    if not labels:
        return "?"
    counts = Counter(labels)
    top, n = counts.most_common(1)[0]
    text = f"{'nothing' if top == '-' else top} {n / len(labels):.0%}"
    if top == "-":
        other = next(((k, v) for k, v in counts.most_common() if k not in ("-", "?")), None)
        if other:
            text += f" (then {other[0]} {other[1] / len(labels):.0%})"
    return text


class LiveCamera:
    """Which fingers the camera sees moving right now, by the same rule as the scoring: positions re-anchored to this
    run's still start, smoothed, and moving where the range over 0.5 s exceeds a threshold set from that still period."""

    def __init__(self, calib: dict):
        self.calib = calib
        self.rest_angles, self.offset = [], None
        self.threshold = np.full(5, 0.15)
        self.frames: deque = deque()          # (time, angles) of the last 0.75 s
        self.last_stamp = None

    def add(self, now: float, stamp, angles, still: bool):
        if stamp == self.last_stamp:
            return
        self.last_stamp = stamp
        self.frames.append((now, np.array(angles, float)))
        while self.frames and self.frames[0][0] < now - 0.75:
            self.frames.popleft()
        if still:
            self.rest_angles.append((now, np.array(angles, float)))

    def _positions(self, angles: np.ndarray) -> np.ndarray:
        from scipy.ndimage import median_filter

        offset = 0.0 if self.offset is None else self.offset
        pos = np.array([camlib.angles_to_pos(a - offset, self.calib) for a in angles])
        return median_filter(pos, size=(min(7, len(pos)) | 1, 1), mode="nearest")

    def finish_rest(self):
        if len(self.rest_angles) < 20:
            return
        times = np.array([t for t, _ in self.rest_angles])
        angles = np.array([a for _, a in self.rest_angles])
        self.offset = np.median(angles, axis=0) - np.array([self.calib[f]["rest"] for f in FINGERS])
        far = [f"{f} {v:+.0f} deg" for f, v in zip(FINGERS, self.offset) if abs(v) > 20]
        if far:      # in a run where this was -25..-45 deg the camera reported the wrong fingers moving
            print(f"\n    WARNING: your rest pose looks unlike the camera calibration ({', '.join(far)}). Hold your hand to "
                  "the camera as you did when calibrating, or stop (Ctrl+C) and run 2_calibrate_camera.cmd again.")
        pos = self._positions(angles)
        ranges = [np.ptp(pos[(times >= t - 0.5) & (times <= t)], axis=0) for t in times if t - times[0] >= 0.5]
        if ranges:
            self.threshold = np.clip(1.5 * np.percentile(ranges, 95, axis=0), 0.12, 0.25)

    def moving(self, now: float):
        recent = [a for t, a in self.frames if t >= now - 0.5]
        if len(recent) < 5:
            return None
        return np.ptp(self._positions(np.array(recent)), axis=0) > self.threshold


# ----------------------------------------------------------------------------- running a test
def run(a):
    script = make_script(a.seed, a.scale)
    total = script[-1]["t1"]
    dev = open_device(a.port, a.baud)
    cfg = dev.configure(a.rate, 4, 1000)
    cam = camlib.open_cam(a.cam)
    cam.calib = camlib.FakeCam.FAKE_CALIB if a.cam == "fake" else camlib.load_calib(a.subject, DATA)
    problems = camlib.calib_problems(cam.calib) if cam.calib else ["no calibration file"]
    if problems:
        cam.stop()
        raise SystemExit("Camera calibration is unusable:\n  " + "\n  ".join(problems)
                         + "\nRun scripts\\2_calibrate_camera.cmd in testing/fingerMotion first.")
    cam.mcp_sign = cam.calib.get("mcp_sign", 1.0)
    cam.save_video = a.save_video
    predictor = None
    try:
        predictor = FingerPredictor(cfg.rate_hz, path=a.live_model, min_conf=a.live_confidence)
        print(f"Live display uses {predictor.path.name}, finger confidence {a.live_confidence:g}")
    except SystemExit as e:
        print(f"No live model ({e}); the run is still recorded.")

    print(f"\n{len(script)} instructions, about {PRE_S + total + POST_S:.0f} s. Hold your hand where the camera sees all of "
          "it, palm roughly toward the camera, as in the calibration.")
    if not a.yes:
        input("Relax your hand, then press Enter and hold STILL until the first instruction... ")

    rows, arrivals, state = [], [], {"run": True, "says": "learning rest..."}
    samples: deque = deque(maxlen=4000)
    fresh = threading.Event()

    def reader():
        while state["run"]:
            block = dev.read_samples()
            if block:
                rows.extend(block)
                arrivals.append((time.perf_counter(), len(rows) - 1))
                samples.extend(block)
                fresh.set()

    def live_model():
        fs = predictor.fs
        hop, done = int(round(0.1 * fs)), 0
        while state["run"]:
            if not fresh.wait(0.1):
                continue
            fresh.clear()
            while len(rows) - done >= hop:           # data arrives in blocks: step through them 0.1 s at a time
                done += hop
                if done >= predictor.window_samples:
                    raw = np.array(rows[done - predictor.window_samples:done], float)[:, 2:8]
                    raw[:, :3] *= cfg.accel_g_per_lsb
                    raw[:, 3:] *= cfg.gyro_dps_per_lsb
                    predictor.predict(raw, dt=hop / fs)
                    state["says"] = "learning rest..." if predictor.base_feat is None else names(predictor.active)

    cam.begin_log()
    dev.start()
    threads = [threading.Thread(target=reader, daemon=True)]
    if predictor:
        threads.append(threading.Thread(target=live_model, daemon=True))
    for th in threads:
        th.start()
    t0 = time.perf_counter()
    tm = t0 + PRE_S
    if hasattr(cam, "follow"):                       # fake camera: wiggle the asked fingers
        def follow(host_t):
            rel = host_t - tm
            pos = np.full(5, 0.5)
            for s in script:
                if s["t0"] <= rel < s["t1"]:
                    for f in s["asked"]:
                        pos[SHORT.index(f)] = 0.5 - 0.4 * abs(np.sin(np.pi * (rel - s["t0"])))
            return pos
        cam.follow = follow
    watcher = LiveCamera(cam.calib)
    said_step, anchored, last_line = None, False, ""
    tally: list[tuple[float, str, str]] = []      # (seconds since the first instruction, camera, model)

    def conclude(done_step):
        """The answer for a finished instruction: what was picked most often while it ran (edges left out)."""
        if done_step is None or done_step["kind"] == "relax":
            return None
        picked = [(c, m) for t, c, m in tally if done_step["t0"] + SKIP_START_S <= t <= done_step["t1"] - SKIP_END_S]
        cam_text = most_picked([c for c, _ in picked if c != "?"])
        model_text = most_picked([m for _, m in picked if not m.startswith("learning")])
        print("\r" + " " * 100 + f"\r    MOST PICKED   camera: {cam_text}\n                  model:  {model_text}")
        return f"last: cam {cam_text} | model {model_text}"

    try:
        while (now := time.perf_counter()) < tm + total + POST_S:
            rel = now - tm
            step = next((s for s in script if s["t0"] <= rel < s["t1"]), None)
            if rel >= -0.3 and not anchored:
                watcher.finish_rest()
                anchored = True
            if step is None and said_step is not None and rel >= total:
                last_line = conclude(said_step) or last_line
                said_step = None
            if step is not None and step is not said_step:
                last_line = conclude(said_step) or last_line
                said_step = step
                if hasattr(dev, "moving"):
                    dev.moving = step["kind"] in ("finger", "all", "hand", "finger+hand")
                print(f"\n>>> {step['say']}  ({step['seconds']:.0f} s)", flush=True)
                record.beep(1200 if step["kind"] != "relax" else 600, 80)
            stamp, valid, ang = cam.latest
            if valid:
                watcher.add(now, stamp, ang, still=-PRE_S + 1.0 < rel < -0.3)
            mask = watcher.moving(now) if valid else None
            seen = "?" if mask is None else names(mask)
            if step is not None:
                tally.append((rel, seen, state["says"]))
            title = "HOLD STILL" if rel < 0 else (f"{step['say']}  [{step['t1'] - rel:.0f}]" if step else "done")
            cam.overlay = [title, f"CAMERA sees: {seen if valid else 'NO HAND'}", f"MODEL says: {state['says']}",
                           *([last_line] if last_line else [])]
            print(f"\r    now  camera: {seen:<30s} model: {state['says']:<30s}", end="", flush=True)
            time.sleep(0.03)
    except KeyboardInterrupt:
        print("\n  stopped early - nothing saved")
        return None
    finally:
        state["run"] = False
        for th in threads:
            th.join(2)
        dev.stop()
        cam_log = cam.end_log()
        calib = cam.calib
        cam.overlay = []
        cam.stop()
        dev.close()

    spec = Spec(a.subject, {}, 1, "med", "still", "none", "eval", "camera_eval")
    tl = ScriptTimeline(total)
    rec = record.finalize(rows, arrivals, spec, cfg, tl, cam_log, tm, calib)
    folder = RUNS / time.strftime("%Y%m%d-%H%M%S") / a.subject / "eval"
    path = record.save(rec, cfg, folder)
    run_dir = folder.parents[1]
    (run_dir / "script.json").write_text(json.dumps(dict(
        script=script, seed=a.seed, live_model=str(predictor.path.name) if predictor else None,
        live_confidence=a.live_confidence, file=path.name), indent=2))
    print(f"\n\nsaved: {run_dir}   (samples {len(rec['t'])}, lost {rec['stats']['seq_gaps']})")
    return run_dir


# ----------------------------------------------------------------------------- scoring
def default_configs() -> list[tuple[str, Path, float]]:
    out = []
    trees = next((MODELS / n for n in ("fingers_jay_trees5.joblib", "fingers_jay_trees.joblib") if (MODELS / n).exists()),
                 None)
    if trees:
        out += [(f"trees ({trees.stem}), confidence {c:g}" if c else f"trees ({trees.stem})", trees, c)
                for c in (0.0, 0.6, 0.7)]
    for n in ("fingers_jay_boost3.joblib", "fingers_jay.joblib"):
        if (MODELS / n).exists():
            out.append((f"boosting ({Path(n).stem})", MODELS / n, 0.0))
            break
    if not out:
        newest = sorted(MODELS.glob("fingers_*.joblib"), key=lambda p: p.stat().st_mtime)
        if newest:
            out.append((newest[-1].stem, newest[-1], 0.0))
    return out


def replay(r: Recording, path: Path, conf: float):
    """The app's real live predictor over the saved samples. Returns window start indices, length, decisions (n, 5)."""
    pred = FingerPredictor(r.fs, path=path, min_conf=conf)
    L, hop = int(round(pred.m["win"] * r.fs)), max(1, int(round(pred.m["hop"] * r.fs)))
    sig = np.hstack([r.acc, r.gyr])
    starts = np.arange(0, len(sig) - L + 1, hop)
    act = np.zeros((len(starts), 5), bool)
    for k, s in enumerate(starts):
        pred.predict(sig[s:s + L], dt=hop / r.fs)
        act[k] = pred.active
    return starts, L, act


def camera_windows(r: Recording, starts, L):
    """Per window: which fingers the camera saw moving (more than half of the window), and whether it saw the hand."""
    moving = r.cam_moving()
    ok = r.df["cam_ok"].to_numpy(float)
    return (np.array([moving[s:s + L].mean(axis=0) > 0.5 for s in starts]),
            np.array([ok[s:s + L].mean() >= 0.8 for s in starts]))


def window_steps(r: Recording, script, starts, L) -> np.ndarray:
    """Index of the instruction each window lies fully inside (edges left out), else -1."""
    rel0, rel1 = r.rel[starts], r.rel[starts + L - 1]
    out = np.full(len(starts), -1)
    for i, s in enumerate(script):
        out[(rel0 >= s["t0"] + SKIP_START_S) & (rel1 <= s["t1"] - SKIP_END_S)] = i
    return out


def pct(num, den) -> str:
    return f"{num / den:.0%} ({int(den)})" if den else "-"


def short_label(label: str) -> str:
    return (label.replace("trees (fingers_jay_trees5)", "trees").replace("trees (fingers_jay_trees)", "trees")
            .replace("boosting (fingers_jay_boost3)", "boosting").replace(", confidence ", " "))


def score_run(run_dir: Path, configs) -> str:
    info = json.loads((run_dir / "script.json").read_text())
    script = info["script"]
    r = load_all(run_dir)[0]
    if not r.has_cam:
        raise SystemExit("this run has no camera data (was the hand ever visible?)")
    results = []
    for label, path, conf in configs:
        starts, L, act = replay(r, path, conf)
        results.append((label, act, starts, L))
    starts, L = results[0][2], results[0][3]
    cam, cam_ok = camera_windows(r, starts, L)
    step = window_steps(r, script, starts, L)
    kind = np.array([script[i]["kind"] if i >= 0 else "" for i in step])
    asked = np.array([[i >= 0 and f in script[i]["asked"] for f in SHORT] for i in step])

    answers = ["## What was picked most often during each instruction", "",
               "The set of fingers named in the most windows of that instruction, and its share.", "",
               "| instruction | camera | " + " | ".join(short_label(label) for label, *_ in results) + " |",
               "|---|---|" + "---|" * len(results)]
    for i, st in enumerate(script):
        sel = (step == i) & cam_ok
        if st["kind"] != "relax" and sel.any():
            answers.append(f"| {st['say']} | {most_picked([names(m) for m in cam[sel]])} | "
                           + " | ".join(most_picked([names(m) for m in act[sel]]) for _, act, *_ in results) + " |")
    doubts = []
    for j, f in enumerate(SHORT):
        sel = np.array([i >= 0 and script[i]["kind"] == "finger" and script[i]["asked"] == [f] for i in step]) & cam_ok
        if sel.any():
            share = cam[sel].mean(axis=0)
            if share.max() > share[j] + 0.1:
                doubts.append(f"asked for {f}: the camera saw {f} move in {share[j]:.0%} of windows but "
                              f"{SHORT[share.argmax()]} in {share.max():.0%}")
    for name, kinds in (("still", ("still", "relax")), ("hand only", ("hand",))):
        sel = np.isin(kind, kinds) & cam_ok
        if sel.any() and cam[sel].mean(axis=0).max() > 0.1:
            share = cam[sel].mean(axis=0)
            doubts.append(f"{name}: the camera reported {SHORT[share.argmax()]} moving in {share.max():.0%} of windows")
    if doubts:
        answers += ["", "**Treat the camera columns with care in this run.** Either your fingers did move this way, or "
                    "the camera misread them (it saves no video, so this report cannot tell which):", ""]
        answers += [f"- {d}" for d in doubts]
    out = [f"# Camera-scored live test - {run_dir.name}", "", *answers, "",
           f"Hand tracked well in {cam_ok[step >= 0].mean():.0%} of the scored windows (the others are left out). "
           f"Windows are 0.5 s, one every 0.1 s; the first {SKIP_START_S:g} s of each instruction is not scored. "
           "Numbers in brackets = windows; neighbouring windows overlap, so they are not independent trials.", "",
           "## How far to trust the camera here", "",
           "Share of windows in which the camera says each finger moves:", "",
           "| instruction | " + " | ".join(SHORT) + " |", "|---|" + "---|" * 5]
    rows = [(f"move {f}", np.array([i >= 0 and script[i]["kind"] == "finger" and script[i]["asked"] == [f] for i in step]))
            for f in SHORT]
    rows += [("all fingers", kind == "all"), ("still (should be 0%)", (kind == "still") | (kind == "relax")),
             ("hand only (should be 0% if fingers stayed put)", kind == "hand"),
             ("index while hand moves", kind == "finger+hand")]
    for name, sel in rows:
        sel = sel & cam_ok
        out.append(f"| {name} | " + (" | ".join(f"{v:.0%}" for v in cam[sel].mean(axis=0)) if sel.any()
                                     else " | ".join(["-"] * 5)) + f" |")

    single = (kind == "finger") & cam_ok
    moved_asked = single & (cam & asked).any(axis=1)            # one finger asked AND the camera saw it move
    any_move = np.isin(kind, ("finger", "all")) & cam_ok & cam.any(axis=1)
    quiet = np.isin(kind, ("still", "relax")) & cam_ok & ~cam.any(axis=1)
    hand_only = (kind == "hand")                                 # by instruction: no camera needed
    moving_hand = (kind == "finger+hand")
    out += ["", "## Models and settings, all on the same movements", "",
            "| model / setting | notices a finger moving | **asked:** names the asked finger | **camera:** of the fingers "
            "it named, camera saw them move | **camera:** of the fingers the camera saw move, it named | false finger: "
            "still | false finger: hand only | notices: index while hand moves |", "|---|" + "---|" * 7]
    for label, act, _, _ in results:
        named = act & any_move[:, None]
        truth = cam & any_move[:, None]
        out.append(f"| {label} | {pct(act[any_move].any(axis=1).sum(), any_move.sum())} "
                   f"| **{pct((act & asked)[moved_asked].any(axis=1).sum(), moved_asked.sum())}** "
                   f"| {pct((named & truth).sum(), named.sum())} | {pct((named & truth).sum(), truth.sum())} "
                   f"| {pct(act[quiet].any(axis=1).sum(), quiet.sum())} "
                   f"| {pct(act[hand_only].any(axis=1).sum(), hand_only.sum())} "
                   f"| {pct(act[moving_hand].any(axis=1).sum(), moving_hand.sum())} |")
    share = cam[any_move].mean() if any_move.any() else 0.0
    out += ["", f"For comparison: a model that always named all five fingers would score {share:.0%} in the first "
            "\"camera\" column and 100% in the second.", "",
            "## Which finger did it name? (windows where the asked finger really moved, per the camera)", ""]
    for label, act, _, _ in results:
        out += [f"### {label}", "", "| asked \\ named | " + " | ".join(SHORT) + " | nothing | windows |",
                "|---|" + "---|" * 7]
        for j, f in enumerate(SHORT):
            sel = moved_asked & asked[:, j]
            if sel.any():
                cells = [f"**{v:.0%}**" if k == j else f"{v:.0%}" for k, v in enumerate(act[sel].mean(axis=0))]
                out.append(f"| {f} | " + " | ".join(cells) + f" | {(~act[sel].any(axis=1)).mean():.0%} | {sel.sum()} |")
            else:
                out.append(f"| {f} | " + " | ".join(["-"] * 6) + " | 0 (camera never saw it move) |")
        out.append("")
    report = "\n".join(out)
    (run_dir / "report.md").write_text(report, encoding="utf-8")
    return report


def parse_configs(items):
    """--config path[@confidence], e.g. models/fingers_jay_trees5.joblib@0.6"""
    if not items:
        return default_configs()
    out = []
    for item in items:
        path, _, conf = item.partition("@")
        out.append((f"{Path(path).stem}" + (f", confidence {conf}" if conf else ""), Path(path), float(conf or 0)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--cam", required=True, help="webcam index, or 'fake'")
    p.add_argument("--port", default="auto")
    p.add_argument("--baud", type=int, default=460800)
    p.add_argument("--rate", type=int, default=416)
    p.add_argument("--subject", default="jay", help="whose camera calibration to use")
    p.add_argument("--seed", type=int, default=None, help="finger order (default: different every time)")
    p.add_argument("--scale", type=float, default=1.0, help="make every instruction longer or shorter")
    p.add_argument("--live-model", help="model shown on screen (default: newest in app/models)")
    p.add_argument("--live-confidence", type=float, default=0.0)
    p.add_argument("--yes", action="store_true", help="start without waiting for Enter")
    p.add_argument("--save-video", action="store_true",
                   help="keep the camera video of the run, to check what really happened (review_video.py)")
    s = sub.add_parser("score")
    s.add_argument("folder")
    for q in (p, s):
        q.add_argument("--config", action="append", help="model[@confidence] to score; repeat for several")
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if a.cmd == "run":
        if a.seed is None:
            a.seed = int(time.time()) % 100000
        folder = run(a)
        if folder is None:
            return
    else:
        folder = Path(a.folder)
    configs = parse_configs(a.config)
    if not configs:
        raise SystemExit("no models in app/models - train one first (train_fingers.py)")
    print(f"\nScoring {len(configs)} model setting(s) on the same data...", flush=True)
    print(score_run(folder, configs))
    print(f"\nreport: {folder / 'report.md'}")


if __name__ == "__main__":
    main()
