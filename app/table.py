"""Table mode: hand position from the IMU alone, made usable by moving in short stop -> move -> stop pieces.

Why it works: position error from a constant accelerometer error grows with time squared, so a single 1 s move is
accurate to well under a centimetre, and every stop tells us the true velocity (zero). For each move we
  1. integrate the world-frame linear acceleration into velocity (with 0.1 s of pre-roll before motion was detected);
     orientation is gyro-only during the move so the push isn't mistaken for a tilt,
  2. at the stop, the velocity should be 0; whatever is left is error. Assume it grew linearly over the move and
     subtract it (this removes a constant accelerometer / gravity-leak error exactly),
  3. integrate the corrected velocity -> the move's displacement, add it to the last rest point.
Table: the hand slides on a surface, so vertical acceleration is ignored (no up/down drift).

Orientation and calibration are the hand tracker's (testing/handMotion/hand_tracker.py, unchanged); only the
position part is different.
"""
from __future__ import annotations

import collections
import math
import time

import numpy as np

import glove  # noqa: F401
import hand_tracker as ht

G = ht.G
# box edges by point index: 4 points = a rectangle on the table, 8 = a box (5-8 straight above 1-4)
EDGES = {4: [(0, 1), (1, 2), (2, 3), (3, 0)],
         8: [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]}


class SegmentTracker(ht.Tracker):
    def __init__(self, fs=416.0, table=True, still_s=0.3, still_g=0.012, move_g=0.01, still_dps=6.0,
                 max_move_s=4.0, max_jump=1.0, **kw):
        self.max_jump = max_jump                 # metres: one hand move can't be longer than this; longer = error
        self.table, self.still_s, self.max_move_s = table, still_s, max_move_s
        self.still_g, self.move_g, self.still_dps = still_g, move_g, still_dps
        # 4-point workspace (set_points): anchors in the "mat" frame, and the measured -> mat transform
        self.anchors = None
        self.nd = 2                              # dimensions of the workspace: 2 = 4 points on a table, 3 = 8-point box
        self.f_s, self.f_R, self.f_t = 1.0, np.eye(2), np.zeros(2)
        self.snap_r, self.margin = 0.06, 0.05
        super().__init__(fs=fs, **kw)

    def _start_calib(self, seconds):
        super()._start_calib(seconds)
        self._reset_motion()

    def _reset_motion(self):
        self.p_rest = np.zeros(3)
        self.moving = False
        self.lin_s = 0.0                         # smoothed |linear acceleration| in g (starts a move)
        self.a_avg = None                        # 60 ms average of the raw accel vector (g)
        self.a_lp = None                         # 20 ms smoothed raw accel (g)
        self.a_rest = None                       # raw accel at the last rest = the "nothing happening" reference
        self.wig = 0.0                           # smoothed |accel - its 60 ms average| in g (ends a move)
        self.pre = collections.deque(maxlen=max(1, int(0.1 * self.fs)))
        self.seg_v, self.seg_lin, self.seg_t, self.seg_dt, self.T = [], [], [], [], 0.0
        self.v = np.zeros(3)
        self.v_disp = np.zeros(3)                # velocity for the on-screen estimate DURING a move (see _step)
        self.b_est = np.zeros(3)                 # acceleration error learned from previous moves (m/s^2)
        self.rest_trail = [np.zeros(3)]          # corrected rest points, for drawing the path
        self.last_move = None
        self.n_moves = 0
        self.too_long = False

    def update(self, s, t_recv):
        _, t_us, ax, ay, az, gx, gy, gz = s
        with self.lock:
            dt = 1.0 / self.fs
            if self.prev_t_us is not None:
                d = ((t_us - self.prev_t_us) % (1 << 32)) / 1e6
                self.dev_s += d
                if 0 < d < 0.1:
                    dt = d
            self.prev_t_us = t_us
            self.offsets.append(t_recv - self.dev_s)
            self.n += 1
            if self.state == "calibrating":     # same calibration as the hand tracker
                self.calib.append((ax, ay, az, gx, gy, gz))
                if len(self.calib) >= self.calib_needed:
                    c = np.array(self.calib)
                    if c[:, 3:].std(0).max() > 8.0 or abs(np.linalg.norm(c[:, :3].mean(0)) - 1) > 0.15:
                        self.calib, self.msg = [], "Moved during calibration - hold still..."
                        return
                    self.bias = c[:, 3:].mean(0)
                    am = c[:, :3].mean(0)
                    self.g_ref = float(np.linalg.norm(am))
                    self.q = ht.quat_from_accel(am)
                    self.p[:] = 0
                    self.trail.clear()
                    self._reset_motion()
                    # the "nothing happening" reference = the 2 s calibration average (not one noisy sample)
                    self.a_avg, self.a_lp, self.a_rest = am.copy(), am.copy(), am.copy()
                    self.still_count = round(self.still_s * self.fs)   # we were just still for 2 s
                    self.stationary = True
                    self.state, self.msg = "tracking", "Origin set - this spot is home (space = set home again)"
                    if self.anchors is not None:              # re-centered on point 1: put it back exactly there
                        home = np.zeros(3)
                        home[:self.nd] = self.anchors[0]
                        self.p_rest = self._from_mat(home)
                        self.p = self.p_rest.copy()
                        self.rest_trail = [self.p.copy()]
                        self.msg = "Re-centered on point 1"
                    self.recenter_time = time.perf_counter()
                return

            g = (gx - self.bias[0], gy - self.bias[1], gz - self.bias[2])
            # Level the orientation with gravity ONLY once the hand is confirmed still. Otherwise the filter would
            # treat a push as a tilt and swallow part of the move (or a slow push entirely). Gyro-only otherwise.
            n_still = max(1, round(self.still_s * self.fs))
            level = (not self.moving) and self.still_count >= n_still
            self.q = ht.madgwick_imu(self.q, math.radians(g[0]), math.radians(g[1]), math.radians(g[2]),
                                     ax, ay, az, dt, self.beta if level else 0.0)
            lin = (ht.quat_to_R(self.q) @ np.array([ax, ay, az]) - np.array([0, 0, self.g_ref])) * G
            if self.table:
                lin[2] = 0.0
            k = 1 - math.exp(-dt / 0.02)                      # 20 ms smoothing
            self.lin_s += k * (np.linalg.norm(lin) / G - self.lin_s)
            gmag = math.sqrt(g[0] ** 2 + g[1] ** 2 + g[2] ** 2)
            a_raw = np.array([ax, ay, az])
            if self.a_avg is None:
                self.a_avg, self.a_lp, self.a_rest = a_raw.copy(), a_raw.copy(), a_raw.copy()
            self.a_avg += (1 - math.exp(-dt / 0.06)) * (a_raw - self.a_avg)
            self.a_lp += k * (a_raw - self.a_lp)
            self.wig += k * (np.linalg.norm(a_raw - self.a_avg) - self.wig)
            quiet = self.wig < self.still_g and gmag < self.still_dps

            if not self.moving:
                # at rest the raw accel vector should match the rest reference; a push of any speed changes it
                dev = float(np.linalg.norm(self.a_lp - self.a_rest))
                still_now = quiet and dev < 0.6 * self.move_g
                self.still_count = self.still_count + 1 if still_now else 0
                self.stationary = self.still_count >= n_still
                # follow slow changes (hand settling, re-levelling): quickly once confirmed still, slowly while merely
                # quiet - so a reference that is slightly off can never lock it out of "still" for good
                if self.stationary:
                    self.a_rest += (1 - math.exp(-dt / 0.5)) * (self.a_lp - self.a_rest)
                elif quiet and dev < self.move_g:
                    self.a_rest += (1 - math.exp(-dt / 1.5)) * (self.a_lp - self.a_rest)
                self.pre.append((dt, lin))
                if dev > self.move_g or gmag > 1.5 * self.still_dps:   # a move starts
                    self.moving, self.too_long = True, False
                    self.v[:] = 0
                    self.seg_v, self.seg_lin, self.seg_t, self.seg_dt, self.T = [], [], [], [], 0.0
                    for d0, l0 in self.pre:                    # pre-roll: the start of the move before we noticed
                        self._step(d0, l0)
                    self.still_count = 0
                    self.msg = "moving..."
                return
            # moving: "stopped" = the raw accel stopped changing, gyro quiet, and nothing big left after gravity
            # real slides leave 1-3 deg of tilt error (gyro-only during the move), i.e. 0.02-0.05 g of fake acceleration
            # at the stop, so "stopped" can't require that to be ~0: it is judged on the raw sensor being quiet
            # (with a loose cap on what's left after gravity). That leftover is then removed in _finish_move.
            still_now = quiet and self.lin_s < 0.06
            self.still_count = self.still_count + 1 if still_now else 0
            self.stationary = self.still_count >= n_still
            self._step(dt, lin)
            if self.stationary:                                # the move ended: true velocity is 0 now
                self._finish_move()
            elif self.T > self.max_move_s and not self.too_long:
                self.too_long = True
                self.msg = "long move - stop for a moment so it can correct itself"

    def _step(self, dt, lin):
        self.v = self.v + lin * dt                            # raw velocity: what the end-of-move correction uses
        self.T += dt
        self.seg_v.append(self.v.copy())
        self.seg_lin.append(np.asarray(lin, float).copy())
        self.seg_t.append(self.T)
        self.seg_dt.append(dt)
        # on-screen estimate while moving (the corrected answer only exists once the hand stops):
        # subtract the error learned from earlier moves, and let the velocity leak away (1 s) so a leftover error
        # can't carry the hand off screen. It undershoots a little on long moves; the stop snaps it to the right spot.
        self.v_disp = (self.v_disp + (lin - self.b_est) * dt) * math.exp(-dt / 1.0)
        off = self.p - self.p_rest + self.v_disp * dt
        n = np.linalg.norm(off)
        self.p = self._clamp(self.p_rest + (off if n < 0.5 else off * 0.5 / n))

    def _finish_move(self):
        V, t, d = np.array(self.seg_v), np.array(self.seg_t), np.array(self.seg_dt)
        T = t[-1]
        # 1) tilt error: at the stop the hand is still, so any acceleration left after removing gravity is gravity
        #    leaking through an orientation that drifted during the move. Assume that leak grew linearly from 0
        #    and remove its effect on velocity (integral of leak * t/T = leak * t^2 / 2T).
        n_tail = max(1, round(self.still_s * self.fs))
        leak = np.mean(self.seg_lin[-n_tail:], axis=0)
        V = V - np.outer(t ** 2 / (2 * T), leak)
        # 2) whatever velocity is still left at the stop is error too: remove it assuming it grew linearly
        Vc = V - np.outer(t / T, V[-1])
        disp = (Vc * d[:, None]).sum(0)
        if t[-1] > 0.25:                                      # learn this move's acceleration error for the next live estimate
            rate = V[-1] / t[-1]
            if np.linalg.norm(rate) < 1.0:
                self.b_est = 0.5 * self.b_est + 0.5 * rate
        rejected = np.linalg.norm(disp) > self.max_jump
        if rejected:                                          # impossible for one hand move: it's drift, throw it away
            disp = np.zeros(3)
        self.p_rest = self._clamp(self.p_rest + disp)
        snapped = self._snap(only_near=True)
        self.p = self.p_rest.copy()
        self.rest_trail = (self.rest_trail + [self.p.copy()])[-200:]
        self.v[:] = 0
        self.v_disp[:] = 0
        self.moving = False
        self.pre.clear()
        self.a_rest = self.a_lp.copy()
        self.n_moves += 1
        self.last_move = disp
        self.msg = (f"move {self.n_moves}: {np.linalg.norm(disp[:2] if self.table else disp) * self.f_s * 100:.1f} cm (corrected)"
                    + (f" - snapped to point {snapped}" if snapped else "")
                    + (" - IGNORED: too long to be real, stop more often" if rejected else ""))

    # ---------------------------------------------------------------- 4-point workspace
    def _to_mat(self, p):
        q = np.array(p, float).copy()
        n = self.nd
        q[:n] = self.f_s * self.f_R @ q[:n] + self.f_t
        return q

    def _from_mat(self, q):
        p = np.array(q, float).copy()
        n = self.nd
        p[:n] = self.f_R.T @ (p[:n] - self.f_t) / self.f_s
        return p

    def _clamp(self, p):
        """Keep a (measured-frame) position inside the 4 points' box (+ margin)."""
        if self.anchors is None:
            return p
        q = self._to_mat(p)
        lo, hi = self.anchors.min(0) - self.margin, self.anchors.max(0) + self.margin
        q[:self.nd] = np.clip(q[:self.nd], lo, hi)
        return self._from_mat(q)

    def _snap(self, only_near: bool):
        """Stopped on (or near) one of the 4 points -> put the position exactly there. Returns the point number."""
        if self.anchors is None:
            return 0
        q = self._to_mat(self.p_rest)
        d = np.linalg.norm(self.anchors - q[:self.nd], axis=1)
        k = int(np.argmin(d))
        if only_near and d[k] > self.snap_r:
            return 0
        q[:self.nd] = self.anchors[k]
        self.p_rest = self._from_mat(q)
        return k + 1

    def force_stop(self):
        """Enter pressed during setup = "I'm holding still here": end the current move now (velocity = 0), with the
        usual correction. Needed in mid-air, where a hand is never still enough for the automatic stop."""
        with self.lock:
            if not self.moving or len(self.seg_t) < 2:
                return False
            self._finish_move()
            self.still_count = round(self.still_s * self.fs)
            self.stationary = True
            self.msg += " (stopped by Enter)"
            return True

    def clear_points(self):
        """Forget the workspace (back to plain table mode, positions in the measured frame)."""
        with self.lock:
            p_meas = self.p.copy()
            self.anchors, self.nd = None, 2
            self.f_s, self.f_R, self.f_t = 1.0, np.eye(2), np.zeros(2)
            self.p, self.p_rest = p_meas, p_meas.copy()
            self.rest_trail = [p_meas.copy()]

    def snap_nearest(self):
        """Key press: 'I'm on a point now' -> snap to the nearest one, however far the estimate drifted."""
        with self.lock:
            if self.moving or self.anchors is None:
                return 0
            k = self._snap(only_near=False)
            self.p = self.p_rest.copy()
            self.rest_trail = (self.rest_trail + [self.p.copy()])[-200:]
            self.msg = f"snapped to point {k}"
            return k

    def set_points(self, measured, size=None):
        """measured: 4 or 8 rest positions (this tracker's frame).
          4 points: corners on the table, going 1 -> 2 -> 3 -> 4 around the box.
          8 points: those 4, then 5, 6, 7, 8 = straight above 1, 2, 3, 4 (a 3D box).
        size: real side lengths in metres - (1-2, 2-3) for 4 points, (1-2, 2-3, height 1-5) for 8 - or None.
        With a size, fits scale + rotation + offset (measured -> real) so every later position is scale-corrected
        and the box is drawn square to the grid. Returns (scale, fit error in m), or None if points overlap."""
        n = len(measured)
        nd = 3 if n == 8 else 2
        M = np.array([np.asarray(m, float)[:nd] for m in measured])
        if min(np.linalg.norm(M[i] - M[j]) for i, j in EDGES[n]) < 0.03:
            return None                              # two points on top of each other: nothing to fit
        if size is None:
            s, R, t, anchors, err = 1.0, np.eye(nd), np.zeros(nd), M.copy(), 0.0
        else:
            best = None
            for sign in (1, -1):                     # walked around the box either way
                a, b = size[0], sign * size[1]
                T = np.array([[0, 0], [a, 0], [a, b], [0, b]], float)
                if n == 8:
                    T = np.vstack([np.c_[T, np.zeros(4)], np.c_[T, np.full(4, size[2])]])
                s_, R_, t_ = _similarity(M, T)
                e = float(np.sqrt(((s_ * M @ R_.T + t_ - T) ** 2).sum(1).mean()))
                if best is None or e < best[0]:
                    best = (e, s_, R_, t_, T)
            err, s, R, t, anchors = best
        with self.lock:
            self.nd, self.f_s, self.f_R, self.f_t, self.anchors = nd, s, R, t, anchors
            self.snap_r = max(0.04, min(0.08, 0.2 * min(np.linalg.norm(anchors[i] - anchors[j]) for i, j in EDGES[n])))
            if not self.moving:                      # we are standing on the last point right now
                self._snap(only_near=False)
                self.p = self.p_rest.copy()
            self.rest_trail = [self.p.copy()]
        return s, err

    def snapshot(self):
        s = super().snapshot()
        with self.lock:
            s.update(moving=self.moving, p_rest=self._to_mat(self.p_rest), n_moves=self.n_moves,
                     last_move=None if self.last_move is None else self.last_move.copy() * self.f_s,
                     p=self._to_mat(self.p), p_measured=self.p.copy(),
                     anchors=None if self.anchors is None else self.anchors.copy(),
                     trail=np.array([self._to_mat(x) for x in self.rest_trail + [self.p.copy()]]))
        return s


def _similarity(M: np.ndarray, T: np.ndarray):
    """Least-squares scale s, rotation R, offset t with T ~= s * R @ M + t (Umeyama, 2D or 3D, no reflection)."""
    mm, mt = M.mean(0), T.mean(0)
    Mc, Tc = M - mm, T - mt
    U, S, Vt = np.linalg.svd(Tc.T @ Mc / len(M))
    D = np.diag([1.0] * (M.shape[1] - 1) + [np.sign(np.linalg.det(U @ Vt)) or 1.0])
    R = U @ D @ Vt
    s = float(np.trace(np.diag(S) @ D) / max((Mc ** 2).sum() / len(M), 1e-12))
    return s, R, mt - s * R @ mm
