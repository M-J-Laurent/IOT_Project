#!/usr/bin/env python3
"""Record a demo video (no sound): your real hand from the webcam next to the app's live 3D hand.

  python demo_record.py --cam 0                    window opens; press v to start / stop recording, q to quit
  python demo_record.py --cam fake --port fake     try it without any hardware

The model only gets the board's motion data. The camera picture is only for the viewer: nothing analyses it.
Videos are saved as MP4 in app/demos/ (gitignored). Nothing is edited or re-timed: the delay you see between your finger
and the 3D hand is the real one (model plus, on this Windows PC, USB data arriving in blocks).

Needs OpenCV: run it with testing/fingerMotion/.venv (scripts\\7_demo.cmd on Windows).
"""
from __future__ import annotations

import argparse
import sys
import threading
import time
import warnings
from pathlib import Path

import cv2
import numpy as np

from glove import open_glove
import fingers as fingerlib
import glovesense
import render_gl
from pipeline import Pipeline
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets
from scene import MOUNTS, LiveController

DEMOS = Path(__file__).resolve().parent / "demos"
FPS = 20                        # Windows picks the H.264 bit rate; 30 fps gave ~200 MB per minute, too big for slides
W, H = 1280, 720
TOP, PANEL_H = 64, 560          # title bar height, height of the two picture panels
DARK, GOLD, WHITE, GREY = (61, 34, 7), (48, 165, 206), (255, 255, 255), (150, 150, 150)     # BGR
FONT = cv2.FONT_HERSHEY_SIMPLEX


class Webcam:
    """Newest webcam frame, read in the background so a slow camera never stalls the window. index None = fake."""

    def __init__(self, index: int | None):
        self.index, self.frame, self.run = index, None, True
        if index is not None:
            self.cap = cv2.VideoCapture(index, cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY)
            if not self.cap.isOpened():
                raise SystemExit(f"Cannot open camera {index} (run testing/fingerMotion/scripts/find_camera.cmd)")
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while self.run:
            if self.index is None:
                img = np.full((480, 640, 3), 90, np.uint8)
                cv2.putText(img, f"FAKE CAMERA {time.perf_counter() % 100:5.1f}", (90, 250), FONT, 1.0, WHITE, 2)
                self.frame = img
                time.sleep(1 / FPS)
            else:
                ok, img = self.cap.read()
                if ok:
                    self.frame = img
                else:
                    time.sleep(0.05)

    def stop(self):
        self.run = False
        self.thread.join(2)
        if self.index is not None:
            self.cap.release()


def paste_fit(canvas, img, x, y, w, h):
    """Draw img inside the box, keeping its shape."""
    k = min(w / img.shape[1], h / img.shape[0])
    nw, nh = int(img.shape[1] * k), int(img.shape[0] * k)
    x, y = x + (w - nw) // 2, y + (h - nh) // 2
    canvas[y:y + nh, x:x + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)


def centred(canvas, text, cx, y, scale, color, thick=2):
    (tw, _), _ = cv2.getTextSize(text, FONT, scale, thick)
    cv2.putText(canvas, text, (cx - tw // 2, y), FONT, scale, color, thick, cv2.LINE_AA)


def caption(src) -> tuple[str, tuple]:
    """What the model is saying right now, for the bottom of the picture."""
    model = src.model
    if getattr(src, "err", ""):
        return src.err[:70], (0, 0, 255)
    step = src.banner()
    if step:                                                # the calibration step, also visible if you record it
        return step, GOLD
    if model.base_feat is None:
        return "Hold hand and fingers still: learning what 'still' looks like...", GOLD
    on = [f.upper() for f, a in zip(fingerlib.FINGERS, model.active) if a]
    if on:
        return "Model detects: " + " + ".join(on), (60, 60, 240)
    return "Model detects: no finger moving", WHITE


class Recorder:
    """Plugs into render_gl.run: shows the camera next to the 3D view and writes both into a video."""

    def __init__(self, cam: Webcam, src, mirror: bool, out: Path | None, auto_seconds: float | None = None):
        self.cam, self.src, self.mirror, self.out, self.auto = cam, src, mirror, out, auto_seconds
        self.writer = self.path = None
        self.t0, self.written, self.opened = 0.0, 0, time.perf_counter()
        self.last_preview = 0.0

    # ---- called by render_gl.run
    def attach(self, win, layout, view):
        self.win, self.view = win, view
        self.status = QtWidgets.QLabel()
        self.status.setStyleSheet("font-size: 18px; font-weight: bold;")
        self.picture = QtWidgets.QLabel()
        self.picture.setFixedSize(560, 420)
        self.picture.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        row = QtWidgets.QHBoxLayout()
        layout.removeWidget(view)
        row.addWidget(self.picture)
        row.addWidget(view, stretch=1)
        layout.insertLayout(1, row, 1)
        layout.insertWidget(0, self.status)
        view.setMinimumSize(560, 500)
        win.resize(1200, 820)
        self._say()

    def key(self, name: str) -> bool:
        if name != "v":
            return False
        self.stop() if self.writer else self.start()
        return True

    def tick(self):
        now = time.perf_counter()
        if self.auto is not None and self.writer is None and not self.written and self.src.model.base_feat is not None:
            self.start()                                    # tests: record as soon as the model is ready
        if now - self.last_preview > 1 / FPS and self.cam.frame is not None:
            rgb = cv2.cvtColor(self._camera_image(), cv2.COLOR_BGR2RGB)
            qi = QtGui.QImage(rgb.data, rgb.shape[1], rgb.shape[0], 3 * rgb.shape[1], QtGui.QImage.Format.Format_RGB888)
            self.picture.setPixmap(QtGui.QPixmap.fromImage(qi.copy()).scaled(
                self.picture.size(), QtCore.Qt.AspectRatioMode.KeepAspectRatio))
            self.last_preview = now
        if self.writer:
            due = int((now - self.t0) * FPS) + 1 - self.written     # real time: repeat a frame if the PC fell behind
            if due > 0:
                frame = self.compose()
                for _ in range(min(due, 2 * FPS)):
                    self.writer.write(frame)
                self.written += due
                self._say()
            if self.auto is not None and now - self.t0 >= self.auto:
                self.stop()
                self.win.close()

    # ---- the video
    def _camera_image(self):
        img = self.cam.frame
        return cv2.flip(img, 1) if self.mirror else img

    def _scene_image(self):
        qi = self.view.grabFramebuffer().convertToFormat(QtGui.QImage.Format.Format_RGB888)
        w, h, stride = qi.width(), qi.height(), qi.bytesPerLine()
        a = np.frombuffer(qi.constBits(), np.uint8, h * stride).reshape(h, stride)[:, :3 * w].reshape(h, w, 3)
        return cv2.cvtColor(a, cv2.COLOR_RGB2BGR)

    def compose(self):
        c = np.full((H, W, 3), 255, np.uint8)
        c[:TOP] = DARK
        c[TOP + PANEL_H:] = DARK
        centred(c, "Real hand (camera, for viewing only)", W // 4, 42, 0.8, GOLD)
        centred(c, "GloveSense: one motion sensor on the hand", 3 * W // 4, 42, 0.8, GOLD)
        c[TOP:TOP + PANEL_H, :W // 2] = (30, 30, 30)
        if self.cam.frame is not None:
            paste_fit(c, self._camera_image(), 0, TOP, W // 2, PANEL_H)
        paste_fit(c, self._scene_image(), W // 2, TOP, W // 2, PANEL_H)
        cv2.line(c, (W // 2, TOP), (W // 2, TOP + PANEL_H), GREY, 2)
        text, color = caption(self.src)
        fit = (W - 40) / max(1, cv2.getTextSize(text, FONT, 1.1, 2)[0][0])
        centred(c, text, W // 2, TOP + PANEL_H + 52, 1.1 * min(1.0, fit), color)
        cal = self.src.calibrator
        if cal and cal.state == "done":
            cv2.putText(c, "calibrated for this wearing", (16, H - 14), FONT, 0.55, GREY, 1, cv2.LINE_AA)
        note = "red finger in the 3D view = the model says it is moving"
        if self.src.model.mode == "position":
            note += "; finger bend = experimental curl estimate"
        centred(c, note, W // 2, H - 14, 0.55, GREY, 1)
        return c

    def start(self):
        self.path = self.out or DEMOS / f"demo_{time.strftime('%Y%m%d-%H%M%S')}.mp4"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if sys.platform == "win32":     # H.264 through Windows Media Foundation: plays in PowerPoint
            self.writer = cv2.VideoWriter(str(self.path), cv2.CAP_MSMF, cv2.VideoWriter_fourcc(*"H264"), FPS, (W, H))
        if self.writer is None or not self.writer.isOpened():
            self.writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
        if not self.writer.isOpened():
            self.writer = None
            print("Could not start the video writer.")
            return
        self.t0, self.written = time.perf_counter(), 0
        print(f"\nRECORDING -> {self.path}")
        self._say()

    def stop(self):
        if not self.writer:
            return
        self.writer.release()
        self.writer = None
        print(f"Saved {self.path}  ({self.written / FPS:.1f} s, no sound)")
        self._say()

    def _say(self):
        if self.writer:
            self.status.setText(f"● RECORDING  {int(self.written / FPS)} s      [v] stop")
            self.status.setStyleSheet("font-size: 18px; font-weight: bold; color: #c00000;")
        else:
            saved = f"      last: demos/{self.path.name}" if self.path else ""
            self.status.setText("not recording      [v] start" + saved)
            self.status.setStyleSheet("font-size: 18px; font-weight: bold; color: black;")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default="auto", help="auto | COMx | fake | replay:<recording.csv>")
    ap.add_argument("--cam", required=True, help="webcam index (0, 1, ...) or 'fake'")
    ap.add_argument("--mirror", action="store_true", help="show the camera like a mirror (default: as the camera sees it)")
    ap.add_argument("--finger-model", help="which app/models/*.joblib (default: newest)")
    ap.add_argument("--finger-confidence", type=float, default=0.0)
    ap.add_argument("--finger-mode", choices=["pulse", "position"], default="pulse",
                    help="pulse (default): a detected finger bends by a preset amount. position: EXPERIMENTAL curl "
                         "estimate for every finger (experiments/14_stage3)")
    ap.add_argument("--left", action="store_true", help="draw a left hand")
    ap.add_argument("--no-calibrate", action="store_true", help="don't start with the finger calibration (k starts it)")
    ap.add_argument("--mount", choices=list(MOUNTS), default="auto")
    ap.add_argument("--out", type=Path, help="video file (default: demos/demo_<time>.mp4)")
    ap.add_argument("--test-seconds", type=float, help=argparse.SUPPRESS)   # test: record this long, then close
    args = ap.parse_args()
    warnings.filterwarnings("ignore")

    # the same options `glovesense.py live --fingers trained` would use
    a = argparse.Namespace(port=args.port, fingers="trained", finger_mode=args.finger_mode, finger_model=args.finger_model,
                           finger_confidence=args.finger_confidence, left=args.left, mount=args.mount, table=False,
                           points=0, size=None, position=False, extent=0.09)       # extent: view closer than the app, to fill the panel
    cam = Webcam(None if args.cam == "fake" else int(args.cam))
    glove = pipe = rec = None
    try:
        glove = open_glove(a.port, 416, 4, 1000)
        print(f"Connected: {glove.describe()}")
        one_way = float(glove.ping_ms(20).min()) / 2000.0
        src = glovesense.make_source(a, glove.fs)
        print(f"Fingers: {src.name}  ({src.model.path.name})")
        if not (args.no_calibrate or glove.fake or args.test_seconds):
            if src.calibrator.available:
                print(f"No finger calibration: {src.calibrator.available}")
            else:
                src.calibrator.auto = True
                print("Finger calibration starts after the still reference (about 1 minute). Press k to skip it.")
        pipe = Pipeline(glove, glovesense.make_tracker(glove.fs, one_way), source=src, hist_s=0.5, spring_s=1.0)
        ctl = LiveController(a, pipe, glove, src)
        ctl.keys_help = ("[v] start / stop recording    [space] re-center and re-learn 'still' (keep still)    [q] quit\n"
                         "[k] calibrate fingers again, or skip / cancel it\n"
                         "[m] hand drawn the wrong way round    [t] position on/off    mouse: drag to turn the 3D view, "
                         "scroll to zoom")
        rec = Recorder(cam, src, args.mirror, args.out, args.test_seconds)
        render_gl.run(ctl, on_ready=pipe.start, recorder=rec,
                      duration=args.test_seconds + 20 if args.test_seconds else None)
    finally:
        if rec:
            rec.stop()
        if pipe:
            pipe.stop()
        elif glove:
            glove.close()
        cam.stop()


if __name__ == "__main__":
    main()
