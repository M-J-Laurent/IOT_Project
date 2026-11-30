"""Quick calibration for each wearing: move one finger at a time for a few seconds, then the "which finger" step is
re-fitted on the original training windows plus these new ones. Why: experiments/12_overnight (E9) and experiments/13.

Only "which finger" changes. "Is a finger moving at all" is the same trees as before.

It needs the model's training windows, which train_fingers.py (--model mix) saves next to the model as
<model>.calibdata.npz. A calibrated model is saved in app/calibrations/ (gitignored; NOT app/models, whose newest file
is the app's default). It only fits the wearing it was made in:
    python glovesense.py live --fingers trained --finger-model calibrations/latest.joblib --no-calibrate
"""
from __future__ import annotations

import math
import shutil
import threading
import time
from pathlib import Path

import numpy as np

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
CALIBRATIONS = Path(__file__).resolve().parent / "calibrations"
READY_S, MOVE_S = 3.0, 8.0      # per finger: time to read the instruction, then time moving
SKIP_S = 1.0                    # the first second of moving is not used (reaction time, and the previous finger in the history)
WEIGHT = 5                      # each calibration window counts this many times (experiments/12_overnight E9)
MIN_WINDOWS = 15                # fewer windows than this seen as "finger moving" for any finger: don't use the calibration


def data_path(model_path: Path) -> Path:
    return model_path.with_name(model_path.stem + ".calibdata.npz")


def fit_finger_models(X: np.ndarray, y: np.ndarray) -> list:
    """The "which finger" yes/no model for one finger: extra trees and logistic regression, probabilities averaged.
    train_fingers.py uses this too, so calibration refits exactly the same kind of model."""
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    trees = ExtraTreesClassifier(n_estimators=100, min_samples_leaf=5, max_features="sqrt", random_state=0, n_jobs=-1)
    trees.fit(X, y)
    trees.n_jobs = 1                                    # live: one row at a time, extra threads only add overhead
    return [trees, make_pipeline(StandardScaler(), LogisticRegression(C=0.003, max_iter=3000)).fit(X, y)]


def calibrated_model(model: dict, base_X: np.ndarray, base_A: np.ndarray, X: np.ndarray, finger: np.ndarray) -> dict:
    """A copy of `model` whose finger step also learned from the calibration windows X (rows) of fingers `finger`."""
    A = np.eye(5, dtype=np.int8)[finger]
    XX = np.vstack([base_X, np.repeat(X, WEIGHT, axis=0).astype(np.float32)])
    AA = np.vstack([base_A, np.repeat(A, WEIGHT, axis=0)])
    clf2 = [fit_finger_models(XX, AA[:, j]) if model["clf2"][j] is not None else None for j in range(5)]
    return dict(model, clf2=clf2)


class Calibrator:
    """The guided step. The finger worker calls add() after every prediction (so time is counted in samples, and a
    recording replays the same way); the window reads prompt()."""

    def __init__(self, predictor, auto: bool = False, save: bool = True):
        self.pred, self.auto, self.save = predictor, auto, save
        self.lock = threading.RLock()
        self.original = predictor.m
        self.base_path = Path(predictor.m.get("calibrated_from") or predictor.path)
        if not self.base_path.is_file():
            self.base_path = predictor.path
        self.state = "idle"             # idle | running | fitting | done | failed
        self.message = ""
        self.t = self.t_done = 0.0
        self.rows: list = [[] for _ in FINGERS]
        self.job = 0                    # a cancelled fit that finishes later is ignored
        self.saved: Path | None = None

    @property
    def available(self) -> str:
        """'' if calibration can run with this model, else why not."""
        m = self.original
        if not (m.get("history") and m.get("finger_features_from")):
            return "this model type can't be calibrated (train one with train_fingers.py, --model mix)"
        if not data_path(self.base_path).exists():
            return f"{data_path(self.base_path).name} is missing next to the model: retrain with train_fingers.py"
        return ""

    @property
    def busy(self) -> bool:
        return self.state in ("running", "fitting")

    def toggle(self):
        """Key k: start (or redo) the calibration; while it runs, cancel it and keep the previous model."""
        with self.lock:
            if self.busy:
                self.job += 1
                self._say("failed", "calibration cancelled - press k to start again")
            elif self.available:
                self._say("failed", self.available)
            else:
                self.pred.m = self.original                 # collect with the original model, never a calibrated one
                self.t, self.rows = 0.0, [[] for _ in FINGERS]
                self._say("running", "")

    def cancel(self):
        """For re-center (space): the still reference is being re-learned, so a running collection is void."""
        with self.lock:
            if self.state == "running":
                self.job += 1
                self._say("failed", "calibration cancelled by re-center - press k to start again")

    def _say(self, state: str, message: str):
        self.state, self.message, self.t_done = state, message, time.perf_counter()
        if message:
            print(message)

    def _step(self) -> tuple[int, float]:
        """(finger index, seconds into that finger's turn)."""
        return int(self.t // (READY_S + MOVE_S)), self.t % (READY_S + MOVE_S)

    def add(self, dt: float):
        with self.lock:
            ready = self.pred.base_feat is not None
            if self.auto and ready:
                self.auto = False
                self.toggle()
                return
            if self.state != "running" or not ready:
                return
            self.t += min(dt, 0.2)
            j, within = self._step()
            if j >= len(FINGERS):
                self._finish()
            elif within >= READY_S + SKIP_S and self.pred.p1 == 1:
                self.rows[j].append(self.pred.x[0, self.original["finger_features_from"]:].astype(np.float32))

    def _finish(self):
        short = [f for f, r in zip(FINGERS, self.rows) if len(r) < MIN_WINDOWS]
        if short:
            self._say("failed", f"calibration NOT used: hardly any movement noticed for {', '.join(short)}. "
                                "Press k to redo it with bigger movements.")
            return
        self._say("fitting", "")
        threading.Thread(target=self._fit, args=(self.job, [np.array(r) for r in self.rows]), daemon=True).start()

    def _fit(self, job: int, rows: list):
        try:
            import joblib

            t0 = time.perf_counter()
            d = np.load(data_path(self.base_path))
            X = np.vstack(rows)
            finger = np.repeat(np.arange(5), [len(r) for r in rows])
            m = calibrated_model(self.original, d["X"], d["A"], X, finger)
            m.update(calibrated_from=str(self.base_path), calibrated_at=time.strftime("%Y-%m-%d %H:%M"),
                     calibration_windows=[len(r) for r in rows])
            with self.lock:
                if job != self.job:
                    return
                self.pred.m = m                              # swapped in one step; the still reference stays valid
                note = f"calibrated in {time.perf_counter() - t0:.0f} s"
                if self.save:
                    CALIBRATIONS.mkdir(exist_ok=True)
                    self.saved = CALIBRATIONS / f"calibrated_{time.strftime('%Y%m%d-%H%M%S')}.joblib"
                    joblib.dump(m, self.saved, compress=3)
                    shutil.copyfile(self.saved, CALIBRATIONS / "latest.joblib")
                    note += f", saved calibrations/{self.saved.name} (and latest.joblib)"
                self._say("done", note)
        except Exception as e:                               # keep the demo alive with the uncalibrated model
            with self.lock:
                if job == self.job:
                    self._say("failed", f"calibration failed, using the uncalibrated model: {e}")

    def prompt(self) -> str:
        """The instruction to show big on screen, or '' when there is nothing to say."""
        with self.lock:
            if self.state == "fitting":
                return "Calibration: learning your fingers, keep your hand relaxed..."
            if self.state == "running":
                if self.pred.base_feat is None:
                    return "Calibration starts after the still reference: keep still..."
                j, within = self._step()
                if j >= len(FINGERS):
                    return "Calibration: finishing..."
                name = FINGERS[j].upper()
                if within < READY_S:
                    return f"Calibration {j + 1}/5: get ready for your {name} ({math.ceil(READY_S - within)})"
                return f"MOVE ONLY your {name}: curl and straighten  ({math.ceil(READY_S + MOVE_S - within)})"
            if self.state in ("done", "failed") and time.perf_counter() - self.t_done < 6:
                if self.state == "done":
                    return "Calibration done - move your fingers!"
                return self.message
            return ""
