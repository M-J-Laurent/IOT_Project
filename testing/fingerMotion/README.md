# fingerMotion – IMU recording for finger sensing (XIAO MG24 Sense)

Records accel + gyro from the onboard LSM6DS3TR-C, paced by a metronome so every recording comes with
labels. Modelling/processing plan is in [PLAN.md](PLAN.md).

## Setup (Windows)
```powershell
cd testing\fingerMotion
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```
Flash [firmware/imu_stream/imu_stream.ino](firmware/imu_stream/imu_stream.ino) from the Arduino IDE (same board/library as lab06), then **close the Serial Monitor**.
`data/`, `.venv/`, `figs/` are gitignored.

## Ready-made scripts (`scripts\`, plain `.cmd`, no execution-policy issues)
Settings (subject, camera, rate, baud) live in `scripts\config.cmd`. Run them from anywhere, in order:
| script | what it does |
|---|---|
| `0_setup.cmd` | create `.venv`, install requirements (one-time) |
| `1_speed_test.cmd` | one recording at `RATE`/`BAUD` (default 416 Hz / 460800) then the spectrum: is the link fast enough, where does the signal end? Set the same `BAUD` in the firmware first. |
| `2_calibrate_camera.cmd` | camera calibration, then a 45 s live check |
| `3_record.cmd <protocol> [tag]` | one guided session (`single`, `all`, `combos`, `hand`, `gesture`, `calib`); resumable |
| `4_record_core.cmd [tag]` | `single` + `all` + `hand` in a row. Run again with a new tag after re-mounting the board. |
| `5_analyze.cmd [tags]` | spectra, detector (+settings search, a few minutes), camera anchoring, baseline models (by recording, then by tag). Tags: `main,day2` |

## Recording
```powershell
python record.py ports                                  # find the board
python record.py session single --subject jay           # guided: every finger x 3 paths x 3 speeds (45 sets)
python record.py session all --subject jay              # all fingers together
python record.py session combos --subject jay           # finger pairs/triples + one-opens-while-other-curls
python record.py session hand --subject jay             # still + hand-only (negatives) + fingers while the hand moves
python record.py session gesture --subject jay          # snap, clap, ... (mic comes later)
python record.py session calib --subject newuser        # short per-user calibration (10 sets, ~2 min)
python record.py one --subject jay --fingers index+middle --path 50-0-50 --reps 10 --speed med   # a single custom set
python record.py list ; python view.py data\jay\main\<file>.csv --psd
```
Sessions are **resumable** – anything already recorded is skipped, so you can quit (`q`) and continue tomorrow.
Use `--speeds med` / `--reps 5` to make a session shorter. Use `--tag day2` to start a new session
(re-mount the board between tags – this is what lets us test generalisation later). `--port fake` runs everything without hardware.

Each set: 3 s rest (two warm-up beeps) → metronome-paced movement (one beep per position, **high beep = start of a rep**) → 2 s rest.
Always start and end with fingers at 0.5. Speeds (time between beeps): `slow` 1.0 s, `med` 0.5 s, `fast` 0.25 s.
Keep/redo prompt shows the real sample rate, lost samples and a movement-vs-rest activity ratio, so bad takes are caught immediately.

## Is a take good enough? (`quality.py`)
Every take is judged right after recording: **good / marginal / unusable**, with the reasons. Categories: sensor data
(lost samples, rate, gaps), clipping, **rest period still** (the reference everything is measured against), movement
signal, camera tracking, and whether the camera saw the reps and range you were asked for. Each scores 0-100; any
category at 0 means unusable, otherwise the score is the average of the two worst (< 40 unusable, < 75 marginal). Limits
are in the `CHECKS` table in `quality.py`.
- Unusable take: **Enter redoes it**; `k` keeps it, still marked unusable. A resumed `session` asks for it again.
- `analyze.py` and `app/train_fingers.py` leave unusable takes out (both training **and testing**) and say how many.
  Add `--include-unusable` to keep them. Scores with and without are not the same exam.
- Older recordings: `python quality.py --subject jay --tags main,day2` reports; add `--write` to store the verdicts, which
  makes a resumed session re-record the unusable ones.
- Without a camera only the sensor checks run: they cannot tell whether you moved the right finger.
- **For every take: hold still through the whole 3 s countdown, including takes with hand movement.**

## Webcam ground truth (optional, recommended for the position-regression data)
MediaPipe Hands tracks the hand; each finger's total joint flexion is mapped to 0 / 0.5 / 1 using a per-subject calibration.
```powershell
python record.py --cam 0 camcalib --subject jay            # once per person/setup: hold rest, fist, open hand for 2 s each
python record.py --cam 0 session single --subject jay      # same as before, now also logs camera positions
```
- Add `--cam <index>` to `one` / `session`. The first run downloads the ~8 MB hand model into `models/` (gitignored). A preview window shows the tracked hand and live positions – use it to frame yourself (palm roughly toward the camera, good light, whole hand in view).
- `camcalib` poses (fist, then rest, then open): **rest** = limp and slightly curled, like your hand hanging at your side, *not* held flat; **open** = fingers straight, spread and bent *backwards* at the knuckles (that backward bend is the only thing the camera can use to tell 1.0 from 0.5). Fingers use a signed knuckle angle + PIP/DIP flexion; the thumb uses tip-to-palm distance. It refuses to save a calibration where the poses aren't clearly separated; press `f` at the prompt to save anyway with the open side marked unobservable (camera reads ≤ 0.5 for that finger, use the metronome labels above 0.5). The calibration is per hand – redo it if you switch hands.
- Redo `camcalib` if you move the camera or change the lighting/angle a lot. Angles are measured in 3D so small changes are fine.
- The main CSV gets `cam_thumb … cam_pinky` (camera position resampled onto the IMU timeline) and `cam_ok` (1 = a valid frame within 100 ms). Raw frames at camera rate are in `<name>.cam.csv`.
- **Sync:** both streams share the host PC clock, with t=0 at movement start. Webcam latency is estimated after each take (search window = ±0.45 × the beep spacing, since the movement energy repeats every beat and larger lags are ambiguous; `fast` sets can only resolve ±110 ms) by correlating "how much is moving" in the camera with IMU vibration energy, and printed (`camera delay vs IMU`). It's saved in the `.json` (`stats.cam.delay_s`) but **not** applied to the CSV – shift the `cam_*` columns by it in analysis. Low correlation (< ~0.3) means a bad take.
- Use `--cam` for finger sets (single/all/combos, finger+hand if the hand stays in view). Skip it for walking/hand-only/gesture sets, which only need class labels.
- `--cam fake` simulates a camera for testing.

## Sharing and the combined app
The live app (hand + fingers) is in [`app/`](../../app/README.md). To share recordings with your partner, publish them
into your folder in [`shared/`](../../shared/README.md) (`python shared/share.py data --owner jayzs --subject jay --tags main`,
from the repo root); `analyze.py --data ../../shared/jayzs/data ...` reads those copies. Experiment results and decisions: [`experiments/`](../../experiments/README.md).
The gyro default is now ±1000 deg/s (same as the app; ±500 clipped on fast wrist rotations).

## Analysis tools (`analyze.py`)
```powershell
python analyze.py spectra                      # where is the energy? SNR per band/finger, suggested ODR -> figs/spectra_<rate>Hz.png
python analyze.py detect --plot 3              # lab06-style event detector, scored against camera-observed motion
python analyze.py detect --sweep               # Bayesian search of the settings: best recall with false alarm <= 5% and <= 10 false triggers/min
python analyze.py anchor                       # camera rest-baseline fix (raw vs per-take anchored)
python analyze.py baseline --cv recording      # stage 1/2/3 baseline models (window band-power features + gradient boosting)
python analyze.py baseline --cv tag --prior    # honest split by session; --prior feeds stage 3 the previous position
```
Add `--subject jay --tags main,day2` to any of them to select data. Modules: `dataio.py` (loading, camera anchoring, camera-motion truth),
`dsp.py` (causal filters, detector, scoring), `features.py` (windows, features, labels), `analyze.py` (CLI).
- **Ground truth:** when a take has camera data, "when/which finger moved" comes from the camera (people lag and drift from the beeps by up to ~1 s); the metronome is used only without a camera or for hand/gesture sets.
- **Detector scoring:** recall and false alarm come from finger takes (plus the still take). Takes with hand motion and fingers, hand-only takes and gestures are reported in their own columns. The `--sweep` search maximises recall under a false-alarm limit (`--fa-limit`), and with two or more sessions also scores each result on a session it did not search.
- **Camera calibration is per session:** each take stores the calibration it was labelled with (older sessions: `cam_calib.json` in the session folder).
- **Camera anchoring:** each take's camera positions are shifted so its initial still period reads the calibrated rest pose (raw error vs 0.5 averaged 0.18, anchored 0.012 on the first 15 takes).
- **Features** are normalised against each take's own still baseline (cheapest calibration tier). The first 1 s of every take is ignored (hand settling after pressing Enter).
- Cross-validation is grouped (`--cv recording|tag|subject`); never trust a random split of windows - neighbouring windows are near-duplicates.

## Labelling scheme
Positions: **0 = curled, 0.5 = rest, 1 = open.** A *path* is a loop in percent: `50-0-50` rest→curl→rest, `50-100-50` rest→open→rest, `0-100-0` curl↔open.
Files land in `data/<subject>/<tag>/` and are named by what you did:

```
jay_index+middle_p50-0-50_x10_med_hand-none_gest-none_20261106-143012.csv
│   │            │        │   │   │         │         └ timestamp
│   │            │        │   │   │         └ gesture (snap, clap, none)
│   │            │        │   │   └ hand motion (none, still, wrist-flex, wrist-rotate, arm-swing, translate, walk)
│   │            │        │   └ speed (slow/med/fast)
│   │            │        └ repetitions
│   │            └ path   (mix = different path per finger, see the .json)
│   └ fingers (all, none, or e.g. thumb+pinky)
└ subject
```
A same-named `.json` holds the full spec, sensor settings, stats and units.

CSV columns: `phase` (REST/MOVE/END), `t_s`, `seq`, `aX aY aZ` (g), `gX gY gZ` (deg/s) – same names as lab06 –
`cue` (0 none, 1 beep, 2 accent beep) and `thumb index middle ring pinky` = **nominal** position per sample
(what the position *should* be if you hit every beep, linearly interpolated).

## Sensor settings (changeable without reflashing)
`--rate 104` (default; 13…6660 Hz), `--accel-g 4`, `--gyro-dps 500`, `--baud 115200`.
The serial link is the limit: a data line is ~45 bytes, so 115200 baud carries ~230 samples/s. To record at 208/416/833 Hz raise `BAUD` in the firmware **and** pass the same `--baud` (try 460800, then 921600); the recorder prints lost samples / effective rate after every take, and if commands get garbled (`ERR,CFG,...`) the baud is too high for the board's USB bridge.
lab06 used 100 Hz (useful band < 50 Hz). Recording at 416+ Hz lets the PSD plots (`view.py --psd`) tell us where the finger
energy really is; we can always decimate offline, but can't recover bandwidth we never recorded.

## Caveats
- Firmware is untested on hardware from my side (written against the Seeed `LSM6DS3` library API used in lab06: `settings.*`, `readRegister`, `readRegisterRegion`). If it fails to compile, the first suspects are those calls.
- The recorder and file format were tested with `--port fake`. The camera path was tested with `--cam fake`, the curl math with synthetic hands, and I confirmed the MediaPipe model loads and camera 0 opens – but not with a real hand in front of it, so check the first preview and `camcalib` output (open < rest < curl angles per finger) yourself.
- Nominal labels assume you tracked the beeps; there is some human lag (~100–200 ms). Treat them as weak labels for now (see PLAN.md for the ground-truth upgrade).
