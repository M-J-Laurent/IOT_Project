# Experiment and decision log

Why the system is built the way it is. One row per decision: what we compared, what we measured, what we chose.
Numbers marked *one session* come from a single recording session by one person (`jay/main`) and are optimistic.

## Decisions so far

| # | question | compared | result | decision | evidence |
|---|---|---|---|---|---|
| A | Sensor sample rate for fingers | 104 Hz vs 416 Hz | At 104 Hz the accelerometer was still ~17 dB above the noise at the 52 Hz limit. At 416 Hz, finger takes have 99% of the movement energy below ~78 Hz (accel) / ~22 Hz (gyro), accel >=10 dB above noise to ~146 Hz | 416 Hz (the board really runs at ~432) | `testing/fingerMotion/analyze.py spectra` |
| B | Firmware: why the stream stalled below 416 Hz | I2C bus clock; how "new sample" is detected | The IMU is on `Wire1`, so `Wire.setClock` had no effect (bus at 100 kHz, 1.98 ms per read). "Data changed" detection double-counted samples (501 "samples"/s) because accel and gyro update at different instants | `Wire1` at 400 kHz, wait for both data-ready flags: 431.6/s, 0 lost | `glovesense`/`record.py bench` |
| C | Finger labels | metronome schedule vs webcam (MediaPipe) | People started up to ~1 s after the first beep and drifted from the tempo; webcam saw the real motion | Webcam labels when available, re-anchored to the rest pose of each take (rest reading error 0.18 -> 0.012) | `analyze.py anchor`, `detect --plot` |
| D | Event-detector band and threshold (*one session*, superseded by I) | lab06 2-20 Hz vs a grid of bands/thresholds | Best: 4-45 Hz, 16x still energy (recall 0.87, false alarms 8.5%) vs defaults 2-20 Hz, 8x (recall 0.92, false alarms 16%) | Not yet changed in the app; revisit with a second session | `analyze.py detect --sweep` |
| E | Model features (*one session*, leave-takes-out) | band power only vs + signed features (mean, net change, std, axis correlations) | Amount-of-motion correlation 0.33-0.41 -> 0.55-0.68, direction 63% -> 74%, index F1 0.63 -> 0.82 | Signed features on by default | `analyze.py baseline [--no-rich]` |
| F | Gyro range | +-500 vs +-1000 deg/s | At 500 no finger take clipped (peak 409), but both wrist-rotate takes did (573 = full scale) | +-1000 for recording and the app | `jay/main` raw data |
| G | Hand tracker's input when the sensor runs at 416 Hz | full rate vs low-pass+decimate to 108 Hz vs naive decimation | Same orientation/position behaviour; filtering adds 9.3 ms delay to save <1% of a CPU core | Full rate (the option stays: `--hand-decimate 4`) | [01](01_hand_tracker_rate/results.md) |
| H | Renderer and threading | matplotlib vs OpenGL; where compute goes | matplotlib limits the whole app to single-digit frames/s with >100 ms latency; models cost ~8 ms per update; tracker ~1% of a core | OpenGL window; one reader thread + hand worker + finger worker (threads are enough, no processes) | [02](02_pipeline_and_renderer/results.md) |
| I | How to choose the detector settings (two sessions, search on one, score on the other) | lab06-style default, old grid winner, random search, Bayesian search (TPE); 300 trials, 3 seeds | Held-out recall / false alarm: default 0.77 / 8.4%, grid winner 0.70 / 3.0%, random 0.80 / 4.9%, TPE 0.80 / 6.0%. TPE scored slightly higher on the data it searched (0.805 vs 0.795) but **not** on the held-out session. Very different settings score the same | Limits instead of a weighted score (false alarm <= 5%, <= 10 false triggers/min). Search method matters little here. App defaults not changed | [03](03_detector_search/results.md) |
| J | Is the scoring itself sound? | recall counted with +-0.15 s padding (old) vs unpadded | With padding, Bayesian search "reached" 0.92 held-out recall with a flickering detector (~41 false triggers/min); unpadded, with a trigger limit, 0.80 | Recall and false alarm are both scored on the unpadded output. Recall in D and I is not comparable | [first run](03_detector_search/results_first_run_flawed_scoring.md) |
| K | Does a score from one session survive re-mounting the board? (`main` + `day2`, 25200 windows) | cross-validation leaving out takes vs leaving out a whole session | Takes -> session left out: stage 1 balanced accuracy 0.63 -> 0.57; finger F1 index 0.80 -> 0.73, thumb 0.63 -> 0.57, middle 0.63 -> 0.52, ring 0.51 -> 0.41, pinky 0.57 -> 0.53; exact finger set 0.31 -> 0.22; amount-of-motion correlation 0.58-0.71 -> 0.51-0.64. "Other motion" recognised: 36% -> 17% of windows | Report the leave-a-session-out numbers | `analyze.py --tags main,day2 baseline --cv tag` |
| L | Camera calibration across sessions | one calibration file per person vs one per session | A new `camcalib` overwrote the file, so older sessions were silently re-labelled with the new calibration. The raw angle files showed all 54 `main` camera takes match the old one exactly | Calibration saved in every take and session folder | `dataio.py` |

## Open problems found while measuring
- **Finger movement disturbs table mode.** During finger-only takes (hand meant to be still) the table-mode tracker
  judged the hand "moving" ~93% of the time, about 3 false moves per take, at any sample rate ([01](01_hand_tracker_rate/results.md)).
  Candidate fix to test: freeze/raise table mode's motion thresholds while the finger stage says "finger".
- **Stage 1 does not recognise "other motion"** well: 36% of those windows within known sessions, 17% on an unseen one
  (10 hand-only + 12 gesture takes so far).
- **The detector cannot tell hand motion from finger motion:** even searched settings flag ~75% of hand-only movement.
- **Previous-position prior** (stage 3, leave-a-session-out): correlation 0.51-0.64 -> 0.78-0.84, direction 68-77% ->
  86-88%. But this feeds the *true* previous position from the camera, which the live app does not have. It is an upper
  bound; the realistic test feeds back the model's own previous estimates.
- **Live vs offline finger decisions diverge on an unseen session:** with the model trained on `main`, "which fingers"
  agrees on 88.7% of windows on `main` takes but 64.7% on `day2` takes (stage 1: 97.5% / 95.4%). Cause not yet
  investigated. `app/tests/test_pipeline.py` uses `main`.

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
