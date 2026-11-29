#!/usr/bin/env python3
"""Record finger training data with the fingerMotion recorder (testing/fingerMotion/record.py), unchanged, but:
  * data goes to app/finger_data/ (not into the fingerMotion folder)
  * real beeps on a Mac (the recorder's beeps are Windows-only)
  * sensor settings match the live app: 416 Hz, +-1000 deg/s, 460800 baud

Same commands as record.py, e.g.
  python finger_record.py session single --subject gavin --speeds med --reps 5
  python finger_record.py session all    --subject gavin --speeds med --reps 5
  python finger_record.py session hand   --subject gavin --reps 5
  python finger_record.py list
"""
from __future__ import annotations

import math
import struct
import subprocess
import sys
import wave
from pathlib import Path

import glove  # noqa: F401  (puts testing/fingerMotion on the import path)
import record  # testing/fingerMotion/record.py

HERE = Path(__file__).resolve().parent
DATA = HERE / "finger_data"
SOUNDS = HERE / ".sounds"


def _tone(freq: int, ms: int) -> Path:
    p = SOUNDS / f"{freq}_{ms}.wav"
    if not p.exists():
        SOUNDS.mkdir(exist_ok=True)
        rate, n = 44100, int(44100 * ms / 1000)
        with wave.open(str(p), "w") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)
            fade = max(1, n // 10)
            w.writeframes(b"".join(struct.pack("<h", int(12000 * min(1, i / fade, (n - i) / fade) *
                                                           math.sin(2 * math.pi * freq * i / rate))) for i in range(n)))
    return p


def mac_beep(freq: int, ms: int = 40):
    if sys.platform == "darwin":
        subprocess.Popen(["afplay", str(_tone(freq, max(ms, 60)))], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        record_beep(freq, ms)


record_beep = record.beep
record.beep = mac_beep
record.DATA = DATA

if __name__ == "__main__":
    for f in (600, 800, 1200):  # make the sounds before the first take so the first beep isn't late
        _tone(f, 60)
    args = sys.argv[1:]
    defaults = {"--rate": "416", "--baud": "460800", "--gyro-dps": "1000"}
    extra = [x for k, v in defaults.items() if k not in args for x in (k, v)]
    sys.argv = [sys.argv[0], *extra, *args]
    record.main()
