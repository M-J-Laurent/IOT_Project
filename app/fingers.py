"""Where the 5 finger positions in the live view come from (0 = curled, 0.5 = rest, 1 = open).

  keys    fake fingers you control from the keyboard, to test the 3D hand without a model
  detect  live version of the fingerMotion event detector (lab06 chain): says WHEN a finger moves, not which one
  model   the teammate's finger model from testing/fingerMotion/live.py (see CONTRACT below)
  trained models trained with train_fingers.py (app/finger_live.py), from app/models or shared/<owner>/models

Interface used by pipeline.Pipeline (all optional except positions/status):
  feed(block)        every new sample (N, 6), called in the finger worker thread
  infer(window, dt)  called in the finger worker every 0.1 s of samples, dt = sample time since the last call;
                     needs `window_samples` (how many samples) and `fs` (the rate they are expected at)
  positions(w, dt)   called by the renderer every frame; must be cheap (never runs a model)
"""
from __future__ import annotations

import inspect
import math
import threading

import numpy as np
from scipy import signal

FINGERS = ("thumb", "index", "middle", "ring", "pinky")

CONTRACT = """\
The 'model' source needs testing/fingerMotion/live.py with:

    class FingerPredictor:
        def __init__(self, fs: float):
            ...  # load the saved model file here
        def predict(self, window):
            ...  # window: numpy array (N, 6) = the last 0.5 s of samples,
                 #   columns aX aY aZ (g) and gX gY gZ (deg/s), at fs Hz
            return [thumb, index, middle, ring, pinky]   # each 0 (curled) .. 0.5 (rest) .. 1 (open)

The app calls predict() about 10 times a second."""


class KeyFingers:
    """1-5 toggle a finger between rest and curled, o = all open, f = fist, r = all rest."""
    name = "fake fingers (keys 1-5, o, f, r)"
    window_s = 0.0

    def __init__(self, fs: float):
        self.target = np.full(5, 0.5)
        self.pos = np.full(5, 0.5)

    def key(self, k: str):
        if k in "12345" and len(k) == 1:
            j = int(k) - 1
            self.target[j] = 0.0 if self.target[j] > 0.25 else 0.5
        elif k == "o":
            self.target[:] = 1.0
        elif k == "f":
            self.target[:] = 0.0
        elif k == "r":
            self.target[:] = 0.5

    def positions(self, window, dt: float) -> np.ndarray:
        step = 3.0 * dt  # full curl in about a third of a second
        self.pos += np.clip(self.target - self.pos, -step, step)
        return self.pos.copy()

    def status(self) -> str:
        return ""


class DetectFingers:
    """Streaming copy of testing/fingerMotion/dsp.run_detector with its default settings: 3-sample median ->
    2-20 Hz Butterworth band-pass -> EMA energy (50 ms) -> start above 8x / stop below 3x the still baseline,
    accel and gyro fused by max. The baseline is learned while the hand is still (start-up / re-center).
    Hand motion also excites this band, so it is only meaningful while the hand itself is fairly still."""
    name = "finger-motion detector (when, not which)"
    window_s = 0.0

    def __init__(self, fs: float, band=(2.0, 20.0), tau_s=0.05, hi=8.0, lo=3.0, on_s=0.03, off_s=0.10):
        self.fs = fs
        self.sos = signal.butter(2, [band[0], min(band[1], 0.45 * fs)], "bandpass", fs=fs, output="sos")
        self.a = 1 - math.exp(-1 / (fs * tau_s))
        self.hi, self.lo = hi, lo
        self.on_n, self.off_n = max(1, round(on_s * fs)), max(1, round(off_s * fs))
        self.lock = threading.RLock()  # feed() runs in the finger worker, reset() in the window's key handler
        self.reset()

    def reset(self):
        """Forget the baseline: call while the hand is still (it settles for 1 s, then learns for 1.5 s)."""
        with self.lock:
            self._reset()

    def _reset(self):
        self.zi = np.zeros((2, self.sos.shape[0], 2, 3))
        self.hist = np.zeros((2, 2, 3))
        self.e = np.zeros(2)
        self.base = None
        self.calib = []
        self.n = 0
        self.on, self.up, self.down = False, 0, 0
        self.ratio = 0.0

    def feed(self, block: np.ndarray):
        """block: (N, 6) new samples, accel g + gyro deg/s."""
        if len(block) == 0:
            return
        with self.lock:
            self._feed(block)

    def _feed(self, block: np.ndarray):
        energies = []
        for k, x in enumerate((block[:, :3], block[:, 3:])):
            xx = np.vstack([self.hist[k], x])
            self.hist[k] = xx[-2:]
            med = np.median(np.stack([xx[2:], xx[1:-1], xx[:-2]]), axis=0)        # causal 3-sample median
            y, self.zi[k] = signal.sosfilt(self.sos, med, axis=0, zi=self.zi[k])
            e, zf = signal.lfilter([self.a], [1, self.a - 1], (y ** 2).sum(axis=1), zi=[(1 - self.a) * self.e[k]])
            self.e[k] = e[-1]
            energies.append(e)
        e = np.stack(energies, axis=1)                                              # (N, 2)
        start = self.n
        self.n += len(block)
        if self.base is None:
            settle, learn = int(1.0 * self.fs), int(2.5 * self.fs)
            idx = np.arange(start, self.n)
            self.calib.extend(e[(idx >= settle) & (idx < learn)])
            if self.n >= learn and self.calib:
                self.base = np.maximum(np.mean(self.calib, axis=0), 1e-30)
            return
        for r in (e / self.base).max(axis=1):
            self.up = self.up + 1 if r > self.hi else 0
            self.down = self.down + 1 if r < self.lo else 0
            self.on = (self.up >= self.on_n) if not self.on else (self.down < self.off_n)
            self.ratio = float(r)

    def positions(self, window, dt: float) -> np.ndarray:
        return np.full(5, 0.5)

    def status(self) -> str:
        if self.base is None:
            return "detector: learning still baseline - keep the hand still..."
        return (">>> FINGER MOTION DETECTED <<<" if self.on else "detector: no finger motion") + f"   (energy {self.ratio:5.1f}x still)"


class ModelFingers:
    """Calls a FingerPredictor on the latest samples: the teammate's (testing/fingerMotion/live.py, source 'model')
    or one trained by train_fingers.py (app/finger_live.py, source 'trained'). infer() runs in the pipeline's finger
    worker; positions() only reads the latest result."""
    window_s = 0.0

    def __init__(self, fs: float, which: str = "model", **kw):
        try:
            if which == "trained":
                from finger_live import FingerPredictor
                self.name = "trained finger model (app/models)"
            else:
                from live import FingerPredictor  # testing/fingerMotion is on sys.path (glove.py)
                self.name = "finger model (testing/fingerMotion/live.py)"
        except ImportError as e:
            raise SystemExit(f"Could not load the finger model ({e}).\n\n{CONTRACT}") from None
        self.model = FingerPredictor(fs, **kw)
        if which == "trained":  # say which folder the model really came from (app/models or shared/<owner>/models)
            self.name = f"trained finger model ({self.model.path.parent.parent.name}/models)"
        self.fs = float(getattr(self.model, "fs", fs))
        self.window_samples = int(getattr(self.model, "window_samples", round(0.5 * fs)))
        self.takes_dt = "dt" in inspect.signature(self.model.predict).parameters
        self.lock = threading.Lock()  # reset() comes from the window's key handler, infer() from the worker
        self.pos = np.full(5, 0.5)
        self.err = ""
        self.calibrator = None
        if which == "trained":
            from finger_calib import Calibrator
            self.calibrator = Calibrator(self.model)

    def key(self, k: str):
        if k == "k" and self.calibrator:
            self.calibrator.toggle()

    def banner(self) -> str:
        """A big on-screen instruction (the calibration step), or ''."""
        return self.calibrator.prompt() if self.calibrator else ""

    def reset(self):
        if self.calibrator:
            self.calibrator.cancel()
        with self.lock:
            if hasattr(self.model, "reset"):
                self.model.reset()
            self.pos = np.full(5, 0.5)

    @property
    def on(self) -> bool:
        return bool(getattr(self.model, "moving", False))

    @property
    def active(self):
        """Per-finger 'moving' flags if the model reports them (used to colour each finger)."""
        return getattr(self.model, "active", None)

    def infer(self, window: np.ndarray, dt: float):
        seg = window[-self.window_samples:]
        with self.lock:
            try:
                out = self.model.predict(seg, dt=dt) if self.takes_dt else self.model.predict(seg)
                self.pos = np.clip(np.asarray(out, float).reshape(5), 0, 1)
                self.err = ""
                if self.calibrator:
                    self.calibrator.add(dt)
            except Exception as e:  # keep the demo alive, show the problem on screen
                self.err = f"model error: {e}"

    def positions(self, window, dt: float) -> np.ndarray:
        return self.pos.copy()

    def status(self) -> str:
        return self.err or (self.model.status() if hasattr(self.model, "status") else "")


SOURCES = {"keys": KeyFingers, "detect": DetectFingers, "model": ModelFingers,
           "trained": lambda fs: ModelFingers(fs, "trained")}
