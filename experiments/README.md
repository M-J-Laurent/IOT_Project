# Experiment and decision log

Why the system is built the way it is. One row per decision: what we compared, what we measured, what we chose.
Numbers marked *one session* come from a single recording session by one person (`jay/main`) and are optimistic.

## Decisions so far

| # | question | compared | result | decision | evidence |
|---|---|---|---|---|---|
| A | Sensor sample rate for fingers | 104 Hz vs 416 Hz | At 104 Hz the accelerometer was still ~17 dB above the noise at the 52 Hz limit. At 416 Hz, finger takes have 99% of the movement energy below ~78 Hz (accel) / ~22 Hz (gyro), accel >=10 dB above noise to ~146 Hz | 416 Hz (the board really runs at ~432) | `testing/fingerMotion/analyze.py spectra` |
| B | Firmware: why the stream stalled below 416 Hz | I2C bus clock; how "new sample" is detected | The IMU is on `Wire1`, so `Wire.setClock` had no effect (bus at 100 kHz, 1.98 ms per read). "Data changed" detection double-counted samples (501 "samples"/s) because accel and gyro update at different instants | `Wire1` at 400 kHz, wait for both data-ready flags: 431.6/s, 0 lost | `glovesense`/`record.py bench` |
| C | Finger labels | metronome schedule vs webcam (MediaPipe) | People started up to ~1 s after the first beep and drifted from the tempo; webcam saw the real motion | Webcam labels when available, re-anchored to the rest pose of each take (rest reading error 0.18 -> 0.012) | `analyze.py anchor`, `detect --plot` |
| D | Event-detector band and threshold (*one session*) | lab06 2-20 Hz vs a grid of bands/thresholds | Best: 4-45 Hz, 16x still energy (recall 0.87, false alarms 8.5%) vs defaults 2-20 Hz, 8x (recall 0.92, false alarms 16%) | Not yet changed in the app; revisit with a second session | `analyze.py detect --sweep` |
| E | Model features (*one session*, leave-takes-out) | band power only vs + signed features (mean, net change, std, axis correlations) | Amount-of-motion correlation 0.33-0.41 -> 0.55-0.68, direction 63% -> 74%, index F1 0.63 -> 0.82 | Signed features on by default | `analyze.py baseline [--no-rich]` |
| F | Gyro range | +-500 vs +-1000 deg/s | At 500 no finger take clipped (peak 409), but both wrist-rotate takes did (573 = full scale) | +-1000 for recording and the app | `jay/main` raw data |
| G | Hand tracker's input when the sensor runs at 416 Hz | full rate vs low-pass+decimate to 108 Hz vs naive decimation | Same orientation/position behaviour; filtering adds 9.3 ms delay to save <1% of a CPU core | Full rate (the option stays: `--hand-decimate 4`) | [01](01_hand_tracker_rate/results.md) |
| H | Renderer and threading | matplotlib vs OpenGL; where compute goes | matplotlib limits the whole app to single-digit frames/s with >100 ms latency; models cost ~8 ms per update; tracker ~1% of a core | OpenGL window; one reader thread + hand worker + finger worker (threads are enough, no processes) | [02](02_pipeline_and_renderer/results.md) |

## Open problems found while measuring
- **Finger movement disturbs table mode.** During finger-only takes (hand meant to be still) the table-mode tracker
  judged the hand "moving" ~93% of the time, about 3 false moves per take, at any sample rate ([01](01_hand_tracker_rate/results.md)).
  Candidate fix to test: freeze/raise table mode's motion thresholds while the finger stage says "finger".
- **Stage 1 does not recognise "other motion"** (only 5 hand-only takes): needs more hand-only and gesture data.

## Planned: how the board is mounted (foam / cloth, and where on the hand)
Keep everything else fixed, so that a difference can be attributed to the mount.

| condition tag | mount |
|---|---|
| `mount-bare` | two rubber bands, board on skin (current) |
| `mount-foam` | rubber bands with a thin foam layer between |
| `mount-cloth` | rubber bands with cloth between |
| `place-<where>` | best material, board moved (note the spot, take a photo for the report) |

Per condition, in one sitting: the same set (each finger alone, medium speed, 5 reps, plus a 30-beat still take):
```
python record.py --cam 1 session single --subject jay --speeds med --reps 5 --tag mount-foam-1
python record.py one --subject jay --hand still --reps 30 --tag mount-foam-1
```
- Take the board off and repeat each condition at least once more (`-2`): without a repeat, a difference between
  materials can't be told apart from the ordinary difference between two mountings.
- Do the conditions in a different order the second time (fingers tire and technique drifts).
- Compare per condition: movement/still SNR per finger (`analyze.py spectra --tags ...`), detector recall and false
  alarms (`analyze.py detect --tags ...`), and the baseline scores training on `-1` and testing on `-2`
  (`analyze.py baseline --tags mount-foam-1,mount-foam-2 --cv tag`).

## Adding an experiment
Make `experiments/NN_short_name/` with a `run.py` that regenerates a `results.md` from recorded data, then add a row
above: question, what was compared, what was measured, what we chose. Also record results that did **not** go the way we
expected (see G).
