"""Streaming (causal) anti-alias filter + integer decimation, so one high-rate sensor stream can feed consumers
that want a lower rate.

A block is a float array (N, 8): seq, t_us, aX aY aZ (g), gX gY gZ (deg/s). Only the 6 signal columns are
filtered; seq and t_us are those of the kept sample. The same object must see the stream in order (it carries
filter state and decimation phase across blocks), and the output does not depend on how the stream is chopped
into blocks.
"""
from __future__ import annotations

import numpy as np
from scipy import signal


class Decimator:
    def __init__(self, fs_in: float, factor: int, cutoff_hz: float | None = None, order: int = 4):
        if factor < 1:
            raise ValueError("factor must be >= 1")
        self.factor = int(factor)
        self.fs_in = float(fs_in)
        self.fs_out = self.fs_in / self.factor
        self.cutoff_hz = cutoff_hz if cutoff_hz is not None else 0.4 * self.fs_out  # below the new Nyquist (0.5 fs_out)
        self.sos = signal.butter(order, self.cutoff_hz, "lowpass", fs=self.fs_in, output="sos")
        self.reset()

    def reset(self):
        self.zi = None
        self.phase = 0  # samples until the next one we keep

    @property
    def delay_ms(self) -> float:
        """Group delay of the filter at low frequencies (what it adds to the consumer's latency)."""
        if self.factor == 1:
            return 0.0
        b, a = signal.sos2tf(self.sos)
        _, gd = signal.group_delay((b, a), w=[1.0], fs=self.fs_in)
        return float(gd[0] / self.fs_in * 1000.0)

    def __call__(self, block: np.ndarray) -> np.ndarray:
        if self.factor == 1 or len(block) == 0:
            return block
        x = block[:, 2:8]
        if self.zi is None:  # start in steady state at the first sample, so gravity doesn't ramp up from zero
            self.zi = signal.sosfilt_zi(self.sos)[:, :, None] * x[0]
        y, self.zi = signal.sosfilt(self.sos, x, axis=0, zi=self.zi)
        keep = np.arange(self.phase, len(block), self.factor)
        self.phase = (self.phase - len(block)) % self.factor
        out = block[keep].copy()
        out[:, 2:8] = y[keep]
        return out
