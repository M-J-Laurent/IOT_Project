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
