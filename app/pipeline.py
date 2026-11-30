"""The real-time data path of the app: one sensor stream, several consumers, one shared clock.

    glove ──► reader thread ──┬──► history ring (mount detection, protractor)      raw log CSV (optional, full rate)
              (never blocks)  ├──► hand queue   ──► hand worker:   [optional Decimator] -> tracker.update(every sample)
                              └──► finger queue ──► finger worker: ring buffer -> detector.feed(all samples)
                                                                    / model.infer(window) every `hop_s` of SAMPLES
    renderer (main thread) reads the latest hand snapshot and finger result; it never makes the sensor path wait.

Why threads and not processes: the tracker costs ~1% of a core and the finger models ~8 ms per call at 10 calls/s
(measurements: experiments/README.md). Both fit easily next to a GPU renderer, and threads share data without copies
through pipes. `Pipeline.stats()` reports whether the deadlines are really met (see `glovesense.py bench`).

Synchronisation: every sample carries the board's sequence number and microsecond clock; both consumers get the
same samples in the same order, and every published result says which sample (seq) it is based on.

Copies: each consumer has its own queue and its own view of the stream (the hand path can be filtered/decimated
without touching what the finger path sees). Only the raw full-rate stream is ever saved - any other rate can be
regenerated from it with resample.Decimator.
"""
from __future__ import annotations

import collections
import csv
import math
import queue
import threading
import time

import numpy as np

from resample import Decimator

CSV_HEADER = ["host_s", "seq", "t_us", "ax_g", "ay_g", "az_g", "gx_dps", "gy_dps", "gz_dps"]  # hand_tracker's format


class _Timing:
    """Rolling record of a duration in ms (thread-safe enough: one writer, readers take a copy)."""

    def __init__(self, n: int = 2000):
        self.v = collections.deque(maxlen=n)

    def add(self, ms: float):
        self.v.append(ms)

    def summary(self) -> dict:
        a = np.array(list(self.v))
        if not len(a):
            return dict(median=float("nan"), p95=float("nan"), max=float("nan"), n=0)
        return dict(median=float(np.median(a)), p95=float(np.percentile(a, 95)), max=float(a.max()), n=len(a))


class Pipeline:
    def __init__(self, glove, tracker, source=None, hist_s: float = 0.5, hand_factor: int = 1, log_path=None,
                 spring_s: float = 0.0, hop_s: float = 0.1):
        """source: a finger source from fingers.py (or None). hand_factor: decimate the hand path by this integer
        (the tracker must have been built for glove.fs / hand_factor)."""
        self.g, self.tracker, self.source = glove, tracker, source
        self.fs = glove.fs
        self.spring_s = spring_s
        self.decimator = Decimator(self.fs, hand_factor) if hand_factor > 1 else None
        self.hist = collections.deque(maxlen=max(2, int(hist_s * self.fs)))
        self.hist_lock = threading.Lock()

        self.has_feed = hasattr(source, "feed")
        self.has_infer = hasattr(source, "infer")
        self.window_n = int(getattr(source, "window_samples", 0)) if self.has_infer else 0
        self.hop_n = max(1, round(hop_s * float(getattr(source, "fs", self.fs)))) if self.has_infer else 0

        self.hand_q: queue.Queue = queue.Queue()
        self.finger_q: queue.Queue = queue.Queue()
        self.running = False
        self.errors: list[str] = []
        self.n_samples = 0
        self.lost = 0
        self._last_seq = None
        self.t_start = None
        self.logf = open(log_path, "w", newline="") if log_path else None
        self.logger = csv.writer(self.logf) if self.logf else None
        if self.logger:
            self.logger.writerow(CSV_HEADER)

        # published by the finger worker
        self.finger_seq = None          # seq of the newest sample the last inference used
        self.finger_t_recv = None
        self.timing = {k: _Timing() for k in ("hand_lag", "finger_lag", "infer", "infer_interval", "read_gap")}
        self.skipped_hops = 0

        self.threads = [threading.Thread(target=self._reader, daemon=True, name="reader"),
                        threading.Thread(target=self._guard, args=(self._hand_worker,), daemon=True, name="hand")]
        if source is not None and (self.has_feed or self.has_infer):
            self.threads.append(threading.Thread(target=self._guard, args=(self._finger_worker,), daemon=True,
                                                 name="finger"))
        self.use_finger = len(self.threads) == 3

    # ------------------------------------------------------------------ lifecycle
    def start(self):
        self.running = True
        self.t_start = time.perf_counter()
        self.g.start()
        for th in self.threads:
            th.start()

    def stop(self):
        self.running = False
        for th in self.threads:
            if th.is_alive():
                th.join(timeout=2)
        self.g.close()
        if self.logf:
            self.logf.close()
            self.logf = None

    def window(self):
        """Newest `hist_s` of full-rate samples as (N, 6): aX aY aZ gX gY gZ."""
        with self.hist_lock:
            return np.array(self.hist) if self.hist else None

    # ------------------------------------------------------------------ threads
    def _guard(self, fn):
        try:
            fn()
        except Exception as e:  # a dead worker must be visible on screen, not silent
            self.errors.append(f"{threading.current_thread().name} worker stopped: {e!r}")
            raise

    def _reader(self):
        last = None
        try:
            while self.running:
                block = self.g.read()
                if not block:
                    continue
                t_recv = time.perf_counter()
                if last is not None:
                    self.timing["read_gap"].add((t_recv - last) * 1000)
                last = t_recv
                arr = np.array(block, float)  # (N, 8): seq, t_us, 6 channels
                for s in block:
                    if self._last_seq is not None:
                        self.lost += max(0, int(s[0]) - self._last_seq - 1)
                    self._last_seq = int(s[0])
                self.n_samples += len(block)
                if self.logger:
                    self.logger.writerows([f"{t_recv - self.t_start:.6f}", *s] for s in block)
                with self.hist_lock:
                    self.hist.extend(arr[:, 2:8])
                self.hand_q.put((arr, t_recv))
                if self.use_finger:
                    self.finger_q.put((arr, t_recv))
        except Exception as e:
            self.errors.append(f"reader stopped: {e!r}")
            raise

    def _hand_worker(self):
        while self.running:
            try:
                arr, t_recv = self.hand_q.get(timeout=0.1)
            except queue.Empty:
                continue
            block = self.decimator(arr) if self.decimator else arr
            for row in block:
                self.tracker.update((int(row[0]), int(row[1]), *row[2:8]), t_recv)
            if self.spring_s > 0 and len(arr):  # double-integrated position runs away; ease it back to the origin
                with self.tracker.lock:
                    k = math.exp(-len(arr) / self.fs / self.spring_s)
                    self.tracker.p = self.tracker.p * k
                    self.tracker.v = self.tracker.v * k
            self.timing["hand_lag"].add((time.perf_counter() - t_recv) * 1000)

    def _finger_worker(self):
        try:  # the tree ensembles are tiny: one OpenMP thread is faster than spinning up all cores per call
            from threadpoolctl import threadpool_limits
            limiter = threadpool_limits(limits=1)
        except ImportError:
            limiter = None
        ring = np.zeros((0, 6))
        pending, since, last_infer = [], 0, None
        keep = max(self.window_n, 1)
        try:
            while self.running:
                try:
                    pending = [self.finger_q.get(timeout=0.1)]
                except queue.Empty:
                    continue
                while True:  # take everything that is waiting: if we ever fall behind we skip hops, never queue up
                    try:
                        pending.append(self.finger_q.get_nowait())
                    except queue.Empty:
                        break
                new = np.vstack([a[:, 2:8] for a, _ in pending])
                arr, t_recv = pending[-1]
                if self.has_feed:
                    self.source.feed(new)
                if self.has_infer:
                    ring = np.vstack([ring, new])[-keep:]
                    since += len(new)
                    if since >= self.hop_n and len(ring) >= self.window_n:
                        if last_infer is not None:  # (before the first run we were only filling the window)
                            self.skipped_hops += since // self.hop_n - 1
                        t0 = time.perf_counter()
                        self.source.infer(ring, since / self.fs)
                        t1 = time.perf_counter()
                        self.timing["infer"].add((t1 - t0) * 1000)
                        if last_infer is not None:
                            self.timing["infer_interval"].add((t1 - last_infer) * 1000)
                        last_infer = t1
                        since = 0
                        self.finger_seq, self.finger_t_recv = int(arr[-1, 0]), t_recv
                        self.timing["finger_lag"].add((t1 - t_recv) * 1000)
                else:
                    self.timing["finger_lag"].add((time.perf_counter() - t_recv) * 1000)
        finally:
            if limiter is not None:
                limiter.restore_original_limits()

    # ------------------------------------------------------------------ health
    def stats(self) -> dict:
        el = time.perf_counter() - self.t_start if self.t_start else 0
        return dict(seconds=el, samples=self.n_samples, rate_hz=self.n_samples / el if el else 0.0, lost=self.lost,
                    hand_backlog=self.hand_q.qsize(), finger_backlog=self.finger_q.qsize(),
                    skipped_hops=self.skipped_hops, errors=list(self.errors),
                    **{k: t.summary() for k, t in self.timing.items()})
