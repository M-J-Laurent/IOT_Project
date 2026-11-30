"""Connection to the glove: one XIAO MG24 Sense running the fingerMotion firmware
(testing/fingerMotion/firmware/imu_stream/imu_stream.ino).

Gives samples in the hand tracker's format, so both halves of the project can use the same stream:
    (seq, t_us, ax, ay, az, gx, gy, gz)    accel in g, gyro in deg/s

Nothing in testing/ is changed: this file only imports from there.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "testing" / "handMotion"))
sys.path.insert(0, str(ROOT / "testing" / "fingerMotion"))

import device  # noqa: E402  (teammate's serial link to the firmware)

BAUD = 460800  # must equal `const uint32_t BAUD` in the fingerMotion firmware


class Glove:
    def __init__(self, port: str = "auto", rate: int = 416, accel_g: int = 4, gyro_dps: int = 1000, baud: int = BAUD):
        self.fake = port == "fake"
        self.dev = device.open_device(port, baud)
        if hasattr(getattr(self.dev, "ser", None), "set_buffer_size"):  # Windows: default driver buffer is only 4 KB
            self.dev.ser.set_buffer_size(rx_size=1 << 18)             # (~0.2 s at 416 Hz); 256 KB rides out stalls
        self.cfg = self.dev.configure(rate, accel_g, gyro_dps)
        self.streaming = False

    @property
    def fs(self) -> float:
        return float(self.cfg.rate_hz)

    def describe(self) -> str:
        c = self.cfg
        return f"{c.rate_hz} Hz, +-{c.accel_g} g, +-{c.gyro_dps} deg/s" + ("  [FAKE SENSOR]" if self.fake else "")

    def ping_ms(self, n: int = 30) -> np.ndarray:
        """USB round trip (host -> board -> host) in ms, using the firmware's PING -> READY.
        Must be called before start(). The command is sent slowly (the board drops fast bursts) and the clock
        starts on the final newline, which is the byte that makes the board answer."""
        if self.fake:
            return np.full(n, 1.0)
        if self.streaming:
            raise RuntimeError("ping before start()")
        ser = self.dev.ser
        out = []
        for _ in range(n):
            ser.reset_input_buffer()
            for b in b"PING":
                ser.write(bytes([b]))
                ser.flush()
                time.sleep(0.003)
            t0 = time.perf_counter()
            ser.write(b"\n")
            ser.flush()
            while time.perf_counter() - t0 < 0.5:
                if ser.readline().decode(errors="ignore").strip().startswith("READY"):
                    out.append((time.perf_counter() - t0) * 1000.0)
                    break
            time.sleep(0.01)
        if not out:
            raise SystemExit("No reply to PING - is the fingerMotion firmware uploaded?")
        return np.array(out)

    def start(self):
        self.dev.start()
        self.streaming = True

    def read(self) -> list[tuple]:
        """New samples since the last call: (seq, t_us, ax, ay, az [g], gx, gy, gz [deg/s])."""
        ka, kg = self.cfg.accel_g_per_lsb, self.cfg.gyro_dps_per_lsb
        return [(s[0], s[1], s[2] * ka, s[3] * ka, s[4] * ka, s[5] * kg, s[6] * kg, s[7] * kg)
                for s in self.dev.read_samples()]

    def close(self):
        try:
            if self.streaming:
                self.dev.stop()
        finally:
            self.streaming = False
            self.dev.close()


class ReplayGlove:
    """Plays a recorded CSV back in real time as if it were the board: `--port replay:path/to/file.csv`.
    Reads fingerMotion recordings (t_s, aX..gZ) and hand-tracker recordings (t_us, ax_g..gz_dps), .csv or .csv.gz.
    Loops at the end. `fs` is the rate measured from the file."""

    fake = True

    def __init__(self, path: str, speed: float = 1.0):
        import pandas as pd

        d = pd.read_csv(path)
        if "t_s" in d.columns:
            t = d["t_s"].to_numpy(float)
            x = d[["aX", "aY", "aZ", "gX", "gY", "gZ"]].to_numpy(float)
        else:
            us = d["t_us"].to_numpy(np.int64)
            t = np.r_[0, np.cumsum(np.diff(us) % (1 << 32))] / 1e6
            x = d[["ax_g", "ay_g", "az_g", "gx_dps", "gy_dps", "gz_dps"]].to_numpy(float)
        self.t, self.x, self.speed = t - t[0], x, speed
        self.rate = (len(t) - 1) / (t[-1] - t[0])
        self.span = self.t[-1] + 1.0 / self.rate
        self.name = Path(path).name
        self.i, self.loops, self.t0 = 0, 0, None

    @property
    def fs(self) -> float:
        return float(self.rate)

    def describe(self) -> str:
        return f"REPLAY of {self.name} ({self.rate:.0f} Hz)"

    def ping_ms(self, n: int = 30) -> np.ndarray:
        return np.full(n, 0.0)

    def start(self):
        self.i, self.loops, self.t0 = 0, 0, time.perf_counter()

    def read(self) -> list[tuple]:
        time.sleep(0.004)
        now = (time.perf_counter() - self.t0) * self.speed
        out = []
        while self.loops * self.span + self.t[self.i] <= now:
            seq = self.loops * len(self.t) + self.i
            t_us = int((self.loops * self.span + self.t[self.i]) * 1e6) & 0xFFFFFFFF
            out.append((seq, t_us, *self.x[self.i]))
            self.i += 1
            if self.i == len(self.t):
                self.i, self.loops = 0, self.loops + 1
        return out

    def close(self):
        pass


def open_glove(port: str, rate: int, accel_g: int, gyro_dps: int):
    if port.startswith("replay:"):
        return ReplayGlove(port[len("replay:"):])
    return Glove(port, rate, accel_g, gyro_dps)
