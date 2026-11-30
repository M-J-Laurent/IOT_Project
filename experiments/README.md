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
| M | Why did live and offline finger decisions differ? What should the live still reference be? | learned from the first sample (old) vs after a 0.5 s or 1 s wait vs the offline reference; replayed recordings, model tested on a session it had not seen | With the offline reference they agree 100%, so the reference was the whole difference. Old vs 1 s wait, finger-set agreement: 66.5% -> 94.8% (`day2`), 81.9% -> 97.5% (`main`). Mean finger F1 against the camera: 0.43 -> 0.48 (`day2`), 0.43 -> 0.46 (`main`); stage 1 balanced accuracy about unchanged (0.54 -> 0.53, 0.67 -> 0.67) | Live predictor waits 1 s, then learns for 1.5 s (as the detector already did) | [04](04_live_still_baseline/results.md) |
| N | Which takes are unusable, and does leaving them out of training help? | per-take checks (see `quality.py`); training with all vs without unusable vs the same number removed at random, always tested on every take of the unseen session | 19 of 152 takes unusable, 18 of them because the rest period was not still (mostly takes with hand movement). Timing match to the beeps was rejected as a check: fast takes scoring very low still contained their reps. Training without them: stage 1 0.62 -> 0.64 (random removal 0.62 +- 0.02), finger F1 0.45 -> 0.43 (random 0.42 +- 0.02): **no demonstrated benefit** | Keep the checks to catch bad takes while recording; do not claim they improve the model | [05](05_take_quality/results.md) |
| O | Classifier for the finger stages (Lab 10: SVM) | SVM (RBF, linear), gradient boosting (app), logistic regression, no-learning energy detector, majority class; `main` sessions of both people, folds by recording | Which finger (macro F1): SVM-RBF 0.56, gradient boosting 0.55, linear SVM 0.47, logistic 0.46, majority 0.08. Finger moved (F1): gradient boosting 0.80, SVM 0.78, energy detector 0.76, always "moved" 0.74 | App keeps gradient boosting (best at "finger moved", within 0.01 on "which finger"); SVM is the Lab 10 classifier in the report | [06](06_report_figures/results.md) C |
| P | Sample rate, checked on the model (not just the spectrum, see A) | 416 vs 208 vs 104 Hz (same takes, anti-alias filtered and decimated) | Which finger: SVM 0.56 / 0.55 / 0.50, gradient boosting 0.55 / 0.52 / 0.51. "Finger moved" unchanged (0.77-0.80) | 416 Hz confirmed | [06](06_report_figures/results.md) D |
| Q | Window length | 0.25 vs 0.5 vs 1.0 s | Finger moved: SVM 0.69 / 0.78 / 0.85; which finger 0.57 / 0.56 / 0.60. 1 s is more accurate but reacts 0.5 s later | Keep 0.5 s (responsiveness) | [06](06_report_figures/results.md) D |
| R | Features, on both people (repeats E) | band power only vs signed only vs both | Which finger (SVM): 0.47 / 0.49 / 0.56 | Both | [06](06_report_figures/results.md) D |
| S | Mounting (Gavin; per mount 15 single-finger takes + a still take, board pins up unless flipped) | `mount-bare-1`, `mount-bare-2` (re-strapped), `mount-cloth-1`, `mount-flipped-1`, `place-wrist-1`, `main` (older, pins down); train on one, test on another | Re-strapped or cloth: 0.36-0.41, about the same as within one mount (0.26-0.40). Flipped: 0.10-0.14. Wrist: 0.09-0.22, and only 0.24 when trained there. Old pins-down model on pins-up takes: 0.08-0.19 | Back of the hand, always the same side up; flipping the board needs a new model. Cloth is fine | [06](06_report_figures/results.md) E |
| T | One model for everyone? | train on one person, test on the other (`main`) | Same person 0.49 (Gavin) / 0.57 (Jay); swapped 0.17-0.26 | One model per person (`shared/<owner>/models`) | [06](06_report_figures/results.md) F |
| U | Hand-motion type (still / wrist-flex / wrist-rotate / arm-swing / translate / walk), Gavin `hand-1` | 2 s windows: designed low-frequency features (0.3-16 Hz bands + time stats) vs the finger features (2 Hz+); one person/mount vs pooled | SVM-RBF 0.68, linear SVM 0.82, majority 0.03; finger features instead 0.35. Pooled with other mounts 0.54, with everyone 0.30. Wrist-rotate 0.98, walk 0.85; translate and arm-swing get confused | Hand motion needs its own low-frequency features and a per-person model | [06](06_report_figures/results.md) H |
| V | Angle accuracy of the hand tracker | protractor test, board off the hand, 3 runs | Placed as asked: 0.3 / 1.7 / 1.7 deg error at 0 / 45 / 90 deg. Tracker vs gravity reference within 0.7 deg in 9 of 12 readings; the large errors were placement (board flipped, or twisted on the table) | Under the 5 deg goal | [06](06_report_figures/protractor_runs.md) |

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
- **Nothing checks that the hand really was still while the live reference was learned.** If it moves in the first
  2.5 s after the start or after space, every later finger decision is skewed. Candidate: reject a noisy reference and
  start over. (The replays in [04](04_live_still_baseline/results.md) all start with a deliberate rest.)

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
