"""What the live view shows, independent of the drawing library.

LiveController holds all the behaviour of `glovesense.py live` (mount detection, table / workspace points, keys,
on-screen text) and turns the latest tracker + finger state into a `scene`: a dict of named items. The renderers
(render_gl.py on the GPU, render_mpl.py with matplotlib) only draw those items and forward key presses.

Item formats (colours are RGBA 0..1):
  ("mesh",     verts (N,3), faces [[i,j,k,l], ...], face_rgba, edge_rgba | None)
  ("line",     pts (N,3),  rgba, width, style '-' | '--' | ':', marker_size)
  ("segments", pts (2M,3), rgba, width)              separate line pieces (the table grid)
  ("points",   pts (N,3),  rgba, size)
  ("text",     pos (3,),   text, size)
An item with no points is hidden.
"""
from __future__ import annotations

import collections
import math
import time

import numpy as np

import fingers as fingerlib
import hand_tracker as ht
from table import EDGES

CYAN, BLUE, RED = (0.09, 0.75, 0.81, 0.6), (0.12, 0.47, 0.71, 1.0), (0.84, 0.15, 0.16, 1.0)
ORANGE, GREEN, PURPLE = (1.0, 0.5, 0.05, 0.7), (0.17, 0.63, 0.17, 1.0), (0.58, 0.40, 0.74, 1.0)
BLACK, GRAY, LIGHT = (0.0, 0.0, 0.0, 1.0), (0.45, 0.45, 0.45, 1.0), (0.80, 0.80, 0.80, 1.0)
EMPTY = np.zeros((0, 3))
TABLE_Z = -0.03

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
    # USB toward the wrist, metal side up (Gavin): measured - fingers along board -X, board +Z out of the back of the hand
    "metal-up": np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
    # USB toward the wrist, board flipped over (metal against the hand, pins up)
    "metal-down": np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]),
    "normal": np.eye(3),
    "reversed": np.diag([-1.0, -1.0, 1.0]),
}


def auto_mount(acc_mean, yh_prev, zsign_prev):
    """How the board sits on the hand, from gravity during a still calibration. Works whichever way up it's worn:
      hand flat (palm down, e.g. on a table): gravity is along the board's Z -> tells which side faces up
                                              (out of the back of the hand); finger direction kept from before
      arm hanging at the side:                gravity is in the board's plane -> tells which way the fingers point;
                                              which side faces out is kept from before
    Returns (M, yh, zsign): M = hand axes (thumb side, fingers, back of hand) in board coordinates."""
    up = np.asarray(acc_mean, float) / np.linalg.norm(acc_mean)
    yh, zsign = np.asarray(yh_prev, float), zsign_prev
    if abs(up[2]) > 0.7:
        zsign = 1.0 if up[2] > 0 else -1.0
    else:
        fingers = -up
        fingers[2] = 0.0
        if np.linalg.norm(fingers) > 0.5:
            yh = fingers / np.linalg.norm(fingers)
    zh = np.array([0.0, 0.0, zsign])
    return np.column_stack([np.cross(yh, zh), yh, zh]), yh, zsign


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


def table_grid(half: float) -> np.ndarray:
    """The table surface as line pieces with a 5 cm grid (10 cm when large), just under the hand."""
    step = 0.05 if half <= 0.5 else 0.1
    pts = []
    for v in np.arange(-half, half + 1e-9, step):
        pts += [(v, -half, TABLE_Z), (v, half, TABLE_Z), (-half, v, TABLE_Z), (half, v, TABLE_Z)]
    return np.array(pts)


class LiveController:
    def __init__(self, a, pipeline, glove, source):
        self.a, self.pipe, self.g, self.src = a, pipeline, glove, source
        self.tracker = pipeline.tracker
        self.title = "GloveSense" + ("  [REPLAY]" if hasattr(glove, "loops") else "  [FAKE SENSOR]" if glove.fake else "")
        self.extent = a.extent or (0.35 if a.table else 0.15)
        self.camera = (35.0, -60.0) if a.table else (30.0, -60.0)  # elevation, azimuth (deg)
        self.mirror = 1.0 if a.left else -1.0  # model's +X is the thumb side of a LEFT hand
        self.mount = {"name": a.mount, "M": MOUNTS.get(a.mount) if MOUNTS.get(a.mount) is not None else MOUNTS["metal-up"],
                      "seen": None, "yh": np.array([-1.0, 0.0, 0.0]), "zsign": 1.0}  # default: USB toward the wrist
        self.n_pts = a.points or 0
        self.size_m = tuple(float(v) / 100 for v in a.size.lower().split("x")) if a.size else None
        self.wp = {"measured": [], "done": False, "ready": False}
        self.show_pos = a.position or a.table
        self.lat = collections.deque(maxlen=600)
        self.all_lat: list[float] = []
        self.pending_sample_host = None
        self.frame_times = collections.deque(maxlen=60)
        self.n_frames = 0
        self.first_frame = None
        self.last_t = time.perf_counter()

        keys = "[space] re-center at rest   [t] position on/off   [q] quit"
        if a.fingers == "trained":
            keys += "   [k] calibrate fingers (again) / cancel"
        if a.fingers == "keys":
            keys += "\n[1-5] curl thumb..pinky   [o] open   [f] fist   [r] rest"
        keys += "\n[m] hand drawn wrong way round? press m until it matches your hand"
        if a.points:
            keys += "\n[Enter] record the next point (hold still first)   [n] I'm on a point: snap to it   [c] clear points"
        self.keys_help = keys

        hx, hy, hz = PALM
        self.corners = np.array([[sx * hx, sy * hy, sz * hz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
        self.palm_faces = [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]]

    # ------------------------------------------------------------------ keys
    def refresh_auto(self):
        m = self.mount
        if m["name"] != "auto":
            m["M"] = MOUNTS[m["name"]]
            return
        w = self.pipe.window()
        if w is not None and len(w) > 10:
            m["M"], m["yh"], m["zsign"] = auto_mount(w[:, :3].mean(0), m["yh"], m["zsign"])

    def on_key(self, key: str):
        """key: a character, ' ' or 'enter' (matplotlib's names)."""
        tracker, wp, n_pts = self.tracker, self.wp, self.n_pts
        if n_pts and key == "enter" and wp["ready"] and not wp["done"]:
            snap = tracker.snapshot()
            if snap["moving"]:  # in the air you're never perfectly still: Enter = "I'm stopped"
                tracker.force_stop()
                snap = tracker.snapshot()
            if n_pts == 8 and len(wp["measured"]) == 4:  # the lift: height only, the top 4 corners fill in
                base = np.array(wp["measured"], float)
                h = float(snap["p_measured"][2] - base[0][2])
                if h < 0.03:
                    wp["note"] = f"only {h * 100:.0f} cm up - lift higher (and hold still) before Enter"
                    return
                top = base.copy()
                top[:, 2] += h
                wp["measured"] = list(base) + list(top)
                wp["note"] = f"height {h * 100:.0f} cm"
            else:
                wp["measured"].append(snap["p_measured"])
                wp["note"] = f"point {len(wp['measured'])} set"
                if n_pts == 8 and len(wp["measured"]) == 4:
                    tracker.table = False  # allow up/down for the lift
            print(wp["note"])
            if len(wp["measured"]) == n_pts:
                fit = tracker.set_points(wp["measured"], size=self.size_m)
                if fit is None:
                    wp["measured"] = []
                    wp["note"] = "some points were on top of each other - spread them out and start again from point 1"
                    return
                scale, err = fit
                wp["done"] = True
                tracker.msg = (f"{n_pts} points set" + (f": scale fix x{scale:.2f}, fit error {err * 100:.1f} cm"
                               if self.size_m else " (add --size to also fix the scale)") + ". Stop on a point to snap, n = snap now")
                print(tracker.msg)
            return
        if n_pts and key == "c":  # clear the points and start the setup again
            tracker.clear_points()
            tracker.table = True
            wp.update(measured=[], done=False, note="points cleared - start again from point 1")
            return
        if n_pts and key == "n":
            if not tracker.snap_nearest():
                tracker.msg = "can't snap while moving (or points not set yet)"
            return
        if key == " ":
            tracker.recenter()
            if hasattr(self.src, "reset"):
                self.src.reset()
        elif key == "m":
            names = list(MOUNTS)
            self.mount["name"] = names[(names.index(self.mount["name"]) + 1) % len(names)]
            self.refresh_auto()
            print(f"mount: {self.mount['name']}   (start with: python glovesense.py live --mount {self.mount['name']})")
        elif key == "t":
            self.show_pos = not self.show_pos
        elif key and hasattr(self.src, "key"):
            self.src.key(key)

    def banner(self) -> str:
        """A big instruction for the window (the finger calibration step), or ''."""
        return self.src.banner() if hasattr(self.src, "banner") else ""

    # ------------------------------------------------------------------ one frame
    @staticmethod
    def _point_prompt(k: int) -> str:
        if k == 1:
            return "SETUP: hand on point 1 (a corner), hold still, press Enter"
        if k <= 4:
            return f"SETUP: slide to point {k} (next corner around), stop, press Enter"
        return "SETUP: lift straight UP from point 1 to the box height, hold still, press Enter (5, 6, 7, 8 fill in)"

    def _workspace_items(self, items: dict, s: dict):
        wp, n_pts, tracker = self.wp, self.n_pts, self.tracker
        wp["ready"] = s["state"] == "tracking"
        done = s["anchors"] is not None
        if wp["done"] and not done:
            wp["done"] = False
        pts3 = s["anchors"] if done else np.array([tracker._to_mat(m)[:3] for m in wp["measured"]]).reshape(-1, 3)
        if pts3.shape[1] == 2:  # 4-point box: on the table plane
            pts3 = np.c_[pts3, np.zeros(len(pts3))]
        items["anchors"] = ("points", pts3, BLACK, 9)
        # grow the view (and grid) so every point and the hand stay inside it, never more than +-1 m
        allp = np.vstack([pts3, s["p"][None, :3]])
        need = min(1.0, float(np.abs(allp).max()) + 0.08)
        if need > self.extent:
            self.extent = math.ceil(need / 0.05) * 0.05
        for i in range(n_pts):
            shown = i < len(pts3)
            items[f"label{i}"] = ("text", pts3[i] + [0, 0, 0.012] if shown else None, f" {i + 1}", 12)
        for k, (i, j) in enumerate(EDGES[n_pts]):  # an edge appears once both ends exist
            pts = np.array([pts3[i], pts3[j]]) if max(i, j) < len(pts3) else EMPTY
            items[f"edge{k}"] = ("line", pts, GREEN if done else GRAY, 2.5 if done else 1.5, "-" if done else "--", 0)
        band = np.array([pts3[-1], s["p"]]) if (not done and len(pts3) and wp["ready"]) else EMPTY
        items["band"] = ("line", band, PURPLE, 1.5, ":", 0)  # rubber band: last point -> hand
        faces = [[0, 1, 2, 3]] if n_pts == 4 else [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5],
                                                   [2, 3, 7, 6], [3, 0, 4, 7]]
        items["box"] = ("mesh", pts3 if done else EMPTY, faces, (0.17, 0.63, 0.17, 0.08), None)
        if not done:
            k = len(wp["measured"]) + 1
            presses = 5 if n_pts == 8 else 4
            tracker.msg = (self._point_prompt(k) if wp["ready"] else "hold still...") + \
                          (f"   [{wp['note']}]" if wp.get("note") else "") + f"   ({k - 1} of {presses} set)"

    def frame(self) -> tuple[dict, str]:
        """Returns (items, info text) for this frame."""
        now = time.perf_counter()
        dt, self.last_t = now - self.last_t, now
        a, tracker = self.a, self.tracker
        s = tracker.snapshot()
        self.frame_times.append(now)
        R = ht.quat_to_R(s["q"])
        c = s["p"] if self.show_pos else np.zeros(3)
        if s["recenter_time"] != self.mount["seen"] and s["state"] == "tracking":  # just (re)calibrated: arm is still
            self.mount["seen"] = s["recenter_time"]
            self.refresh_auto()
        RM = R @ self.mount["M"]

        items = {"origin": ("points", np.zeros((1, 3)), BLACK, 6)}
        if a.table:
            items["grid"] = ("segments", table_grid(self.extent), LIGHT, 1.0)
            items["home"] = ("text", np.array([0.0, 0.0, TABLE_Z]), "home", 9)
        items["palm"] = ("mesh", self.corners @ RM.T + c, self.palm_faces, CYAN, BLACK)
        pos = self.src.positions(None, dt)
        moving = getattr(self.src, "on", False)
        per_finger = getattr(self.src, "active", None)
        for j, name in enumerate(fingerlib.FINGERS):
            pts = finger_points(name, pos[j], self.mirror) @ RM.T + c
            lit = per_finger[j] if per_finger is not None else moving
            items[f"finger_{name}"] = ("line", pts, RED if lit else BLUE, 4, "-", 5)
        if self.n_pts:
            self._workspace_items(items, s)
            s = dict(s, msg=tracker.msg)
        tr = s["trail"]
        items["trail"] = ("line", tr if (self.show_pos and tr is not None) else EMPTY, ORANGE, 1.0, "-", 0)
        self.pending_sample_host = s["sample_host"]
        return items, self._info(s, pos, now)

    def _info(self, s, pos, now) -> str:
        a, g = self.a, self.g
        r_, p_, y_ = ht.quat_to_euler_deg(s["q"])
        st = self.pipe.stats()
        since = now - s["recenter_time"] if s["recenter_time"] else 0
        med = np.median(self.lat) if self.lat else float("nan")
        p95 = np.percentile(self.lat, 95) if self.lat else float("nan")
        est = 500 / g.fs + med + 8.3
        tag = "[REPLAY]  " if hasattr(g, "loops") else "[FAKE SENSOR]  " if g.fake else ""
        state = tag + s["state"].upper() + ("  (at rest -> velocity zeroed)" if s["stationary"] and s["state"] == "tracking" else "")
        health = f"pipeline: {st['rate_hz']:.0f} samples/s, lost {st['lost']}, hand lag p95 {st['hand_lag']['p95']:.1f} ms"
        if st["infer"]["n"]:
            health += (f", model {st['infer']['median']:.1f} ms every {st['infer_interval']['median']:.0f} ms"
                       f" (skipped {st['skipped_hops']})")
        lines = [state, s["msg"],
                 f"roll {r_:+6.1f}  pitch {p_:+6.1f}  yaw {y_:+6.1f} deg   |position| {np.linalg.norm(s['p']) * 100:5.1f} cm "
                 f"({'shown' if self.show_pos else 'hidden, press t'})",
                 f"mount: {self.mount['name']}   fingers ({self.src.name}): "
                 + "  ".join(f"{n[:2]} {v:.2f}" for n, v in zip(fingerlib.FINGERS, pos)),
                 self.src.status()]
        if a.table:
            lines.append(f"table: x {s['p'][0] * 100:+6.1f}  y {s['p'][1] * 100:+6.1f} cm from home   moves {s['n_moves']}   "
                         f"{'MOVING' if s['moving'] else 'at rest'}"
                         + (f"   last move {np.linalg.norm(s['last_move'][:2]) * 100:.1f} cm" if s["last_move"] is not None else ""))
        lines += [f"time since re-center: {since:5.0f} s", health,
                  f"sample->frame latency: median {med:5.1f} ms, p95 {p95:5.1f} ms ({self.fps():4.1f} fps)   "
                  f"est. motion->photon ~{est:5.1f} ms"]
        lines += [f"!! {e}" for e in st["errors"]]
        return "\n".join(lines)

    # ------------------------------------------------------------------ measurements
    def fps(self) -> float:
        f = self.frame_times
        return (len(f) - 1) / (f[-1] - f[0]) if len(f) > 2 else 0.0

    def drawn(self):
        """Renderers call this right after a frame has been drawn."""
        self.n_frames += 1
        self.first_frame = self.first_frame or time.perf_counter()
        sh = self.pending_sample_host
        if sh is not None:
            age = (time.perf_counter() - sh) * 1000
            if 0 < age < 2000:
                self.lat.append(age)
                self.all_lat.append(age)

    def report(self) -> dict:
        arr = np.array(self.all_lat[50:] or self.all_lat)
        el = time.perf_counter() - self.first_frame if self.first_frame else 0
        return dict(render_fps=self.n_frames / el if el else 0.0, frames=self.n_frames,
                    sample_to_frame_median_ms=float(np.median(arr)) if len(arr) else float("nan"),
                    sample_to_frame_p95_ms=float(np.percentile(arr, 95)) if len(arr) else float("nan"),
                    pipeline=self.pipe.stats())
