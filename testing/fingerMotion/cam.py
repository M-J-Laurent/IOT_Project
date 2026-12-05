"""Webcam ground truth: MediaPipe hand landmarks -> per-finger curl angle -> calibrated 0..1 position.

Position convention matches the IMU labels: 0 = fully curled, 0.5 = rest, 1 = fully open.
Curl angle = sum of the joint flexion angles of a finger (0 deg = perfectly straight). The three calibration
poses (open hand / relaxed rest / fist) are recorded once per subject by `python record.py camcalib` and the
angle->position map is piecewise linear through them.
"""
from __future__ import annotations

import json
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np

from labels import FINGERS

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
MODEL_PATH = Path(__file__).parent / "models" / "hand_landmarker.task"

# landmark index chains (wrist = 0). Angles are measured at every interior joint of the chain.
CHAINS = {
    "thumb": (0, 1, 2, 3, 4),
    "index": (0, 5, 6, 7, 8),
    "middle": (0, 9, 10, 11, 12),
    "ring": (0, 13, 14, 15, 16),
    "pinky": (0, 17, 18, 19, 20),
}


def finger_parts(lm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """lm: (21,3) landmarks (world coordinates preferred) -> (rigid, mcp), each (5,).

    Fingers: `rigid` = unsigned PIP + DIP flexion (deg); `mcp` = SIGNED knuckle angle (deg): flexion one sign,
    hyperextension (bending back past straight) the other. Which sign is "flexion" depends on the hand, so it is
    decided during calibration (mcp_sign) - see finger_angles. This is what lets 'open' score below 'rest'.
    Thumb: `rigid` = 100 * (1.5 - tip-to-pinky-base distance / hand size), a monotonic opposition/curl measure
    (small distance = thumb across the palm); `mcp` = 0.
    """
    rigid, mcp = np.zeros(5), np.zeros(5)
    lateral = lm[17] - lm[5]
    lateral /= np.linalg.norm(lateral) + 1e-9
    for k, f in enumerate(FINGERS):
        if f == "thumb":
            size = np.linalg.norm(lm[9] - lm[0]) + 1e-9
            rigid[k] = 100.0 * (1.5 - np.linalg.norm(lm[4] - lm[17]) / size)
            continue
        pts = lm[list(CHAINS[f])]
        bones = np.diff(pts, axis=0)
        bones /= np.linalg.norm(bones, axis=1, keepdims=True) + 1e-9
        ang = np.degrees(np.arccos(np.clip((bones[:-1] * bones[1:]).sum(axis=1), -1, 1)))
        rigid[k] = ang[1] + ang[2]
        mcp[k] = ang[0] * np.sign(np.dot(np.cross(bones[0], bones[1]), lateral) or 1.0)
    return rigid, mcp


def finger_angles(lm: np.ndarray, mcp_sign: float = 1.0) -> np.ndarray:
    """(5,) curl score per finger: larger = more curled."""
    rigid, mcp = finger_parts(lm)
    return rigid + mcp_sign * mcp


def angles_to_pos(angles: np.ndarray, calib: dict) -> np.ndarray:
    """Piecewise-linear map through the calibrated (open, rest, curl) scores of each finger -> 0..1.
    A finger whose 'open' is None (open vs rest not resolvable by the camera) never reads above 0.5."""
    out = np.zeros(np.shape(angles))
    for k, f in enumerate(FINGERS):
        c, a = calib[f], np.asarray(angles)[..., k]
        if c.get("open") is None:
            out[..., k] = np.interp(a, [c["rest"], c["curl"]], [0.5, 0.0])
        else:
            out[..., k] = np.interp(a, [c["open"], c["rest"], c["curl"]], [1.0, 0.5, 0.0])
    return out


WINDOW = "hand cam (preview)"
MIN_GAP_OPEN_REST = 8.0  # minimum curl-score gap between the open and rest poses (degrees of flexion for the fingers)
MIN_GAP_REST_CURL = 30.0
# The thumb's score (tip-to-pinky-base distance) spans about half the range of the finger bend angles, so it gets
# smaller gates: (open->rest, rest->curl).
MIN_GAPS = {"thumb": (4.0, 15.0)}


def _gaps(finger: str) -> tuple[float, float]:
    return MIN_GAPS.get(finger, (MIN_GAP_OPEN_REST, MIN_GAP_REST_CURL))


def calib_problems(calib: dict) -> list[str]:
    """Human-readable reasons a calibration can't be used (empty list = OK)."""
    out = []
    for f in FINGERS:
        c = calib.get(f, {})
        g_open, g_curl = _gaps(f)
        if not all(k in c for k in ("open", "rest", "curl")):
            out.append(f"{f}: missing poses")
        elif c["open"] is None:
            if c["curl"] - c["rest"] < g_curl:
                out.append(f"{f}: rest/curl = {c['rest']:.0f}/{c['curl']:.0f} is not clearly increasing (need gap >= {g_curl:.0f})")
        elif c["rest"] - c["open"] < g_open or c["curl"] - c["rest"] < g_curl:
            out.append(f"{f}: open/rest/curl = {c['open']:.0f}/{c['rest']:.0f}/{c['curl']:.0f} is not clearly increasing "
                       f"(need gaps of >= {g_open:.0f} and >= {g_curl:.0f})")
    return out


def drop_unresolved_open(calib: dict) -> list[str]:
    """Mark 'open' unobservable (None) for fingers whose open/rest gap is too small; returns their names."""
    dropped = []
    for f in FINGERS:
        c = calib[f]
        if c["open"] is not None and c["rest"] - c["open"] < _gaps(f)[0]:
            c["open"] = None
            dropped.append(f)
    return dropped


def load_calib(subject: str, data_root: Path) -> dict | None:
    p = data_root / subject / "cam_calib.json"
    return json.loads(p.read_text()) if p.exists() else None


def ensure_model() -> str:
    if not MODEL_PATH.exists():
        MODEL_PATH.parent.mkdir(exist_ok=True)
        print(f"Downloading hand model (~8 MB) to {MODEL_PATH} ...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return str(MODEL_PATH)


class HandCam:
    """Background thread: grabs frames, tracks the hand, shows a preview, optionally logs samples.

    Each sample = (host perf_counter time, valid, curl score[5]); logged samples also carry the raw (rigid[5], mcp[5])
    parts so calibration can pick mcp_sign afterwards. `latest` always holds the most recent one.
    """

    def __init__(self, index: int = 0, preview: bool = True):
        self.index, self.preview = index, preview
        self.latest = (0.0, False, np.zeros(5))
        self.calib: dict | None = None
        self._win_ready = False
        self.mcp_sign = 1.0  # +1/-1: which direction of the signed knuckle angle is flexion (set by calibration)
        self.overlay: list[str] = []  # extra text lines for the preview (app/camera_eval.py)
        self.save_video = False  # also keep the frames of the logged period (video_io.py)
        self._log: list | None = None
        self._run = False
        self._lock = threading.Lock()

    # -- lifecycle
    def start(self):
        import cv2
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self.cv2, self.mp = cv2, mp
        self.cap = cv2.VideoCapture(self.index, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            raise SystemExit(f"Cannot open camera {self.index}")
        opts = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=ensure_model()),
            running_mode=vision.RunningMode.VIDEO, num_hands=1,
            min_hand_detection_confidence=0.5, min_tracking_confidence=0.5)
        self.landmarker = vision.HandLandmarker.create_from_options(opts)
        self._run = True
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()
        for _ in range(100):  # wait for first frame
            if self.latest[0]:
                return
            time.sleep(0.05)
        raise SystemExit("Camera opened but delivered no frames")

    def stop(self):
        self._run = False
        self._th.join(2)
        self.cap.release()
        self.cv2.destroyAllWindows()

    # -- logging window used by the recorder
    def begin_log(self):
        with self._lock:
            self._log = []

    def end_log(self) -> list:
        with self._lock:
            log, self._log = self._log or [], None
        return log

    # -- thread
    def _loop(self):
        cv2, mp = self.cv2, self.mp
        t_ms0 = time.perf_counter()
        while self._run:
            ok, frame = self.cap.read()
            t = time.perf_counter()
            if not ok:
                continue
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            res = self.landmarker.detect_for_video(img, int((t - t_ms0) * 1000))
            valid = bool(res.hand_world_landmarks)
            rigid, mcp = np.zeros(5), np.zeros(5)
            if valid:
                lm = np.array([[p.x, p.y, p.z] for p in res.hand_world_landmarks[0]])
                rigid, mcp = finger_parts(lm)
            ang = rigid + self.mcp_sign * mcp
            self.latest = (t, valid, ang)
            video = []
            if self.save_video and self._log is not None:    # before the preview draws on the frame
                from video_io import pack
                image_lm = [[p.x, p.y, p.z] for p in res.hand_landmarks[0]] if valid else None
                video = [pack(frame, image_lm, lm if valid else None)]
            with self._lock:
                if self._log is not None:
                    self._log.append((t, valid, ang, rigid, mcp, *video))
            if self.preview:
                self._draw(frame, res, valid, ang)

    def _draw(self, frame, res, valid, ang):
        cv2 = self.cv2
        h, w = frame.shape[:2]
        if valid:
            for p in res.hand_landmarks[0]:
                cv2.circle(frame, (int(p.x * w), int(p.y * h)), 3, (0, 255, 0), -1)
        text = "NO HAND" if not valid else (
            "  ".join(f"{f[:2]}={v:.2f}" for f, v in zip(FINGERS, angles_to_pos(ang, self.calib))) if self.calib
            else "  ".join(f"{f[:2]}={v:.0f}deg" for f, v in zip(FINGERS, ang)))
        frame = cv2.flip(frame, 1)  # mirror like a selfie view - BEFORE writing, so the text isn't mirrored too
        cv2.putText(frame, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255) if not valid else (255, 255, 0), 2)
        for k, line in enumerate(list(self.overlay)):
            y = h - 14 - 30 * (len(self.overlay) - 1 - k)
            cv2.putText(frame, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 5)   # outline, then text
            cv2.putText(frame, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
        if not self._win_ready:
            self._win_ready = True
            cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
            try:  # keep the preview visible above the terminal, parked in the top-right corner of the screen
                cv2.setWindowProperty(WINDOW, cv2.WND_PROP_TOPMOST, 1)
                import ctypes
                cv2.moveWindow(WINDOW, max(0, ctypes.windll.user32.GetSystemMetrics(0) - w - 20), 20)
            except Exception:
                pass
        cv2.imshow(WINDOW, frame)
        cv2.waitKey(1)


class FakeCam:
    """Stand-in for testing: follows the IMU recorder's nominal trajectory with a little lag + noise."""

    def __init__(self):
        self.calib = None
        self.follow = None  # set by recorder: callable(host_time) -> (5,) position
        self.latest = (0.0, False, np.zeros(5))
        self.overlay: list[str] = []
        self.save_video = False
        self._log = None
        self._run = False

    def start(self):
        self._run = True
        threading.Thread(target=self._loop, daemon=True).start()

    def stop(self):
        self._run = False

    def begin_log(self):
        self._log = []

    def end_log(self):
        log, self._log = self._log or [], None
        return log

    def _loop(self):
        rng = np.random.default_rng(1)
        while self._run:
            t = time.perf_counter()
            pos = self.follow(t - 0.08) if self.follow else np.full(5, 0.5)
            ang = np.interp(pos, [0.0, 0.5, 1.0], [240, 90, 15]) + rng.normal(0, 2, 5)
            self.latest = (t, True, ang)
            if self._log is not None:
                if self.save_video:                          # a plain test picture with a frame counter
                    import cv2
                    from video_io import pack
                    img = np.full((480, 640, 3), 80, np.uint8)
                    cv2.putText(img, f"fake {len(self._log)}", (40, 240), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)
                    self._log.append((t, True, ang, pack(img, np.full((21, 3), 0.5), np.zeros((21, 3)))))
                else:
                    self._log.append((t, True, ang))
            time.sleep(1 / 30)

    FAKE_CALIB = {f: {"open": 15.0, "rest": 90.0, "curl": 240.0} for f in FINGERS}


def probe_cameras(max_index: int = 6, seconds: float = 2.5, preview: bool = True) -> list[int]:
    """Try camera indices 0..max_index-1 (DirectShow), print what each delivers and show a short labelled preview
    so you can tell which one is the webcam. Returns the working indices."""
    import cv2

    try:  # DirectShow device names, in the same order OpenCV's CAP_DSHOW indices use
        from pygrabber.dshow_graph import FilterGraph

        names = FilterGraph().get_input_devices()
        print("Cameras Windows reports (index: name):")
        for i, n in enumerate(names):
            print(f"  {i}: {n}")
        print()
    except Exception:
        names = []

    found = []
    for i in range(max_index):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        ok, frame = (cap.read() if cap.isOpened() else (False, None))
        if not ok:
            cap.release()
            print(f"  index {i}: nothing")
            continue
        h, w = frame.shape[:2]
        label = f" ({names[i]})" if i < len(names) else ""
        print(f"  index {i}{label}: works, {w}x{h}")
        found.append(i)
        end = time.time() + seconds
        while preview and time.time() < end:
            ok, frame = cap.read()
            if not ok:
                break
            cv2.putText(frame, f"camera index {i}" + (f": {names[i]}" if i < len(names) else ""), (15, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.imshow("camera probe", frame)
            cv2.waitKey(1)
        cap.release()
    cv2.destroyAllWindows()
    return found


def open_cam(spec: str | None):
    if not spec:
        return None
    cam = FakeCam() if spec == "fake" else HandCam(int(spec))
    cam.start()
    return cam
