"""Serial link to the XIAO MG24 firmware (firmware/imu_stream) plus a fake device for testing."""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np


@dataclass
class SensorConfig:
    rate_hz: int
    accel_g: int
    gyro_dps: int
    accel_g_per_lsb: float
    gyro_dps_per_lsb: float


def find_port() -> str:
    from serial.tools import list_ports

    ports = list(list_ports.comports())
    seeed = [p for p in ports if p.vid == 0x2886]  # Seeed Studio vendor id
    pick = seeed or ports
    if len(pick) == 1:
        return pick[0].device
    listing = "\n".join(f"  {p.device}: {p.description}" for p in ports) or "  (none found)"
    raise SystemExit(f"Could not pick a serial port automatically. Use --port COMx. Ports:\n{listing}")


class SerialDevice:
    def __init__(self, port: str, baud: int = 115200):
        import serial

        self.ser = serial.Serial(port, baud, timeout=0.05)
        self.buf = b""

    def _readline(self, timeout: float) -> str | None:
        end = time.time() + timeout
        while time.time() < end:
            line = self.ser.readline().decode(errors="ignore").strip()
            if line:
                return line
        return None

    def _send(self, text: str):
        """Send a command one byte at a time: at high baud rates the board drops characters from a fast burst
        (seen as 'CFG 416 4 500' arriving as 'CFG 416 4 50'). Commands are short, so pacing costs nothing."""
        for b in (text + "\n").encode():
            self.ser.write(bytes([b]))
            self.ser.flush()
            time.sleep(0.003)

    def _cmd(self, text: str, expect: str, check=None, attempts: int = 4, timeout: float = 2.0) -> str:
        """Send `text`, wait for a reply starting with `expect` (and passing `check`). A rejected or garbled command
        (ERR..., or an echo that differs from what was sent) is simply sent again."""
        seen: list[str] = []
        for _ in range(attempts):
            self._send(text)
            end = time.time() + timeout
            while time.time() < end:
                line = self._readline(0.2)
                if not line:
                    continue
                seen.append(line)
                if line.startswith(expect):
                    if check is None or check(line):
                        return line
                    break
                if line.startswith("ERR"):
                    break
            time.sleep(0.05)
        heard = f"Device said: {seen[-4:]}" if seen else "Device sent nothing back."
        raise SystemExit(f"No valid '{expect}' reply to '{text}' after {attempts} tries. {heard}\n"
                         "If the text the board reports receiving looks truncated or garbled, the baud rate is too high "
                         "for this board: lower BAUD in the firmware and --baud / scripts\\config.cmd together (e.g. 230400).")

    def configure(self, rate_hz: int, accel_g: int, gyro_dps: int) -> SensorConfig:
        self._send("STOP")
        time.sleep(0.1)
        self.ser.reset_input_buffer()
        self._cmd("PING", "READY")
        want = [str(rate_hz), str(accel_g), str(gyro_dps)]
        reply = self._cmd(f"CFG {rate_hz} {accel_g} {gyro_dps}", "OK,CFG", check=lambda l: l.split(",")[2:5] == want)
        p = reply.split(",")
        return SensorConfig(int(p[2]), int(p[3]), int(p[4]), float(p[5]), float(p[6]))

    def bench(self) -> dict:
        """Run the firmware's BENCH timing diagnostic; returns its key=value fields as ints."""
        self.ser.reset_input_buffer()
        self._send("BENCH")
        end = time.time() + 10
        while time.time() < end:
            line = self._readline(0.5)
            if line and line.startswith("BENCH,"):
                return {k: int(v) for k, v in (kv.split("=") for kv in line.split(",")[1:])}
        raise SystemExit("No BENCH reply - re-upload the latest firmware (it adds the BENCH command).")

    def start(self):
        self.ser.reset_input_buffer()
        self.buf = b""
        self._cmd("START", "OK,START")

    def stop(self):
        self._send("STOP")

    def read_samples(self) -> list[tuple]:
        """Returns parsed (seq, t_us, ax, ay, az, gx, gy, gz) raw tuples (possibly empty)."""
        self.buf += self.ser.read(max(1, self.ser.in_waiting))
        *lines, self.buf = self.buf.split(b"\n")
        out = []
        for ln in lines:
            p = ln.strip().split(b",")
            if len(p) == 9 and p[0] == b"D":
                try:
                    out.append(tuple(int(v) for v in p[1:]))
                except ValueError:
                    pass
        return out

    def close(self):
        self.ser.close()


class FakeDevice:
    """Synthetic device so the recorder can be tested with no hardware. Set .moving to inject vibration."""

    def __init__(self):
        self.moving = False
        self.cfg: SensorConfig | None = None
        self.t_start = 0.0
        self.n_sent = 0
        self.rng = np.random.default_rng(0)

    def configure(self, rate_hz, accel_g, gyro_dps) -> SensorConfig:
        self.cfg = SensorConfig(rate_hz, accel_g, gyro_dps, accel_g / 32768, {125: 0.004375, 245: 0.00875, 500: 0.0175, 1000: 0.035}.get(gyro_dps, 0.07))
        return self.cfg

    def start(self):
        self.t_start = time.perf_counter()
        self.n_sent = 0

    def stop(self):
        pass

    def read_samples(self) -> list[tuple]:
        time.sleep(0.005)
        c = self.cfg
        due = int((time.perf_counter() - self.t_start) * c.rate_hz)
        out = []
        while self.n_sent < due:
            i = self.n_sent
            t = i / c.rate_hz
            vib = (0.05 * np.sin(2 * np.pi * 15 * t) + 0.03 * self.rng.standard_normal(3)) if self.moving else 0
            a = np.array([0.0, 0.0, 1.0]) + 0.003 * self.rng.standard_normal(3) + vib
            g = 0.2 * self.rng.standard_normal(3) + (np.sin(2 * np.pi * 12 * t) * 15 if self.moving else 0)
            raw = np.r_[a / c.accel_g_per_lsb, g / c.gyro_dps_per_lsb].astype(int)
            out.append((i, int(t * 1e6) & 0xFFFFFFFF, *map(int, raw)))
            self.n_sent += 1
        return out

    def close(self):
        pass


def open_device(port: str, baud: int = 115200):
    if port == "fake":
        return FakeDevice()
    return SerialDevice(find_port() if port == "auto" else port, baud)
