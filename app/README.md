# GloveSense app: hand + fingers from one board

One XIAO MG24 Sense on the back of the hand, running the **fingerMotion firmware**.
This folder only *uses* the code in `testing/` and doesn't change it:

```
board (fingerMotion firmware, 416 samples/s asked, ~432 real, gyro ±1000 deg/s)
   │ USB, 460800 baud
glove.py ─► pipeline.py ── reader thread (only reads + timestamps, never waits)
                 ├─► hand worker   ─► hand tracker (testing/handMotion), every sample      ─► angle + position ┐
                 └─► finger worker ─► detector (every sample) or model (every 0.1 s of data) ─► 5 fingers      ├─► scene.py
                                                                                                              ┘     │
                                                         render_gl.py (GPU window, default) / render_mpl.py ◄───────┘
```
Both paths see the same samples in the same order, tagged with the board's sample number and microsecond clock.
Each has its own queue (its own copy); only the raw full-rate stream is saved (`--log`), and any lower rate can be
regenerated with `resample.py`. Why it's built this way, with measurements: [../experiments/README.md](../experiments/README.md).

## Setup (once)
1. Arduino IDE: open `testing/fingerMotion/firmware/imu_stream/imu_stream.ino`, board **XIAO MG24 (Sense)**, upload. Close the Serial Monitor.
2. Make the app's own Python environment (needs Python 3.11+):
   - **Windows:** double-click `app\setup.cmd` (or run it in a terminal)
   - **Mac/Linux:** `cd app && sh setup.sh`

Then start things with `run.cmd <command>` (Windows) or `./run.sh <command>` (Mac) – no activating needed, e.g.
`run.cmd live` or `run.cmd --port fake live`. Everywhere below, `python glovesense.py` means the same thing
(with the venv activated).

## Commands
| command | what it does |
|---|---|
| `python glovesense.py bench --fingers trained` | runs the live view for 20 s and prints/saves pipeline timing (frames/s, latency, lost samples) |
| `python glovesense.py --port replay:<recording.csv> live --fingers trained` | plays a recording back in real time as if it were the board (`.csv` or `.csv.gz`) – demo and test on real data |
| `python glovesense.py check` | is the board talking? should end with `RESULT: OK` (board lying still) |
| `python glovesense.py live` | 3D hand. Hold still 2 s at your side first. Keys: space re-center, 1-5 curl a finger, o open, f fist, r rest, q quit |
| `python glovesense.py live --fingers detect` | fingers turn red when the finger-motion detector fires (keep the hand itself still) |
| `python glovesense.py live --fingers model` | fingers driven by the trained model (needs `testing/fingerMotion/live.py`, see below) |
| `python glovesense.py latency` | USB round trip -> `results/latency.json` |
| `python glovesense.py record -o still.csv -s 120` | raw samples (104/s) for the hand tracker's analysis |
| `python glovesense.py protractor` | guided 0 / 45 / 90 / 0 deg test -> `results/protractor.md` |

Add `--port fake` to any command to try it without the board. Use `--port /dev/cu.usbmodemXXXX` (Mac) or `--port COM5` (Windows) if auto-detect fails.
Use `live --left` for a left hand. `live --renderer mpl` uses the old matplotlib window if the GPU one won't start
(on some drivers, mainly macOS, OpenGL only draws thin lines; the finger joints are drawn as dots so they stay visible).
Self-checks without a board: `python tests/test_pipeline.py`.

## Live test scored with the webcam
Instead of counting by eye: a guided ~2 minute test with the board and a webcam (Windows; needs
`testing/fingerMotion/.venv` and a camera calibration: `2_calibrate_camera.cmd`).
```
testing\fingerMotion\scripts\6_camera_eval.cmd                          # from the repo root
testing\fingerMotion\scripts\6_camera_eval.cmd --live-confidence 0.6    # only changes what is shown live
```
The camera window shows the instruction, what the camera sees moving and what the model says. Afterwards every model and
confidence setting is replayed over the same movements (default: extra trees at 0 / 0.6 / 0.7 and the boosting model),
and `app/eval_runs/<time>/report.md` is written. `python camera_eval.py score <run folder> --config <model>@<confidence>`
scores a saved run again. Keep the hand in view, also while moving it. Runs are for testing only: don't train on them.

## Saved camera video
`6_camera_eval.cmd` and `3_record.cmd` now keep the camera video and hand landmarks of every run or take
(`SAVEVIDEO=0` in `scripts/config.cmd` turns it off). The videos show you and stay on this computer. From
`testing\fingerMotion`:
```
.venv\Scripts\python.exe review_video.py ..\..\app\eval_runs\<time>            # writes <take>.review.mp4 to watch
.venv\Scripts\python.exe review_video.py ..\..\app\eval_runs\<time> --rerun    # also runs the hand tracker again
```
A saved run can be scored again with any finger model (`camera_eval.py score`), and its camera answers can be checked by
eye or redone with a better hand tracker. Recordings made before this have no video.

## Experimental curl mode
`--finger-mode position` (live view and demo recorder) bends every finger by a small network's estimate of how curled it
is, instead of the preset bend. Needs `app/models/curl_<subject>.npz`. Red still means "the which-finger model says it
is moving". On recorded sessions it beats leaving the hand at rest and keeps unmoved fingers fairly still, but it shows
only about 25-40% of the real movement and is **not tested live** (`../experiments/14_stage3`). Calibration does not
change it. The default is unchanged.

## Quick finger calibration (each time you put the board on)
With a "mix" model, `live --fingers trained` and the demo recorder start with a calibration after the still reference:
for each finger in turn, 3 s to get ready, then 8 s curling and straightening **only that finger** (about 1 minute,
then ~10 s of learning). Only the "which finger" step is re-fitted; "is a finger moving" is unchanged. Press **k** to
skip or cancel it, or to redo it later; `--no-calibrate` turns the automatic start off. If a finger's movement is hardly
noticed, the calibration is refused and the normal model stays.

It needs `<model>.calibdata.npz` next to the model (`train_fingers.py` writes it; a model without one, such as a shared
model, runs uncalibrated). The result is saved to `app/calibrations/` (gitignored) and fits only that wearing:
```
run.cmd live --fingers trained --finger-model calibrations/latest.joblib --no-calibrate     # reuse, board not moved
..\testing\fingerMotion\scripts\6_camera_eval.cmd --live-model calibrations\latest.joblib --config models\fingers_jay_mix.joblib --config calibrations\latest.joblib
```
The second line scores calibrated against uncalibrated on the same movements. Tests so far: recorded sessions only
(`../experiments/13_calibration`); not yet confirmed live.

## Record a demo video (your hand next to the 3D hand, no sound)
Windows, needs `testing/fingerMotion/.venv` and a webcam. From the repo root:
```
testing\fingerMotion\scripts\7_demo.cmd              # add --mirror for a mirror-image camera view
```
It starts with the finger calibration (above); record after it says it's done. Press `v` to start and stop recording, `q` to quit. Videos are saved in `app/demos/` (gitignored) as MP4. The camera
picture is only for the viewer; the model gets only the board's motion data. Nothing is re-timed or edited.

## Table mode: tracking where the hand goes
```
python glovesense.py live --table     # hand flat on a table, still 2 s (that spot = home), then slide it around
python glovesense.py ruler            # accuracy: slide 10 / 20 / 30 cm along a ruler -> results/ruler.md
```
Move in short pieces: slide, stop for about half a second, slide again. Each move is drift-corrected when you stop
(the velocity must be zero then, so whatever is left is error and gets removed), so the hand jumps to its corrected
spot at every stop. One long move without stopping still drifts. Put the hand back on home and press space to reset.
How it works: `app/table.py`.

**Workspace points** (mark spots with tape, or use the corners of a sheet of paper / a box):
```
python glovesense.py live --points                     # 4 corners on the table
python glovesense.py live --points --size 27.9x21.6    # ... letter paper: side 1-2 = 27.9 cm, side 2-3 = 21.6 cm
python glovesense.py live --points 8 --size 30x20x15   # 3D box: 1-4 on the table, then lift up from 1 = height
```
Hold still on point 1 until it says SETUP, then press Enter on every point in order (1 -> 2 -> 3 -> 4 around the box).
For a box (`--points 8`) the 5th Enter is a lift straight up from point 1: that sets the height and the top 4 corners
fill in (free-floating corners in mid-air drift too much to measure one by one). Points appear as you set them, edges get drawn between them, a dotted
line runs from the last point to your hand, and the finished box turns green. For the top points of a 3D box, rest
the hand on something (a shoebox, books) so the stops are clean.
Pressing Enter also counts as "I'm stopped here" (hold still about a second first). `c` clears the points to start
over; the view grows to fit the box (up to 1 m). A single move longer than 1 m is thrown away as drift.
Afterwards: stopping within ~6 cm of a point snaps exactly onto it (all built-up error gone), `n` snaps to the
nearest point when you know you're on one, and the hand can't leave the box. With `--size` it also learns the scale
(e.g. "I measure 24 cm but it's 27.9") and lines the box up with the grid.

## Re-measuring the numbers for the slides
```
python glovesense.py record -o still.csv -s 120     # board flat on the table, don't touch the table
python glovesense.py record -o motion.csv -s 30     # arm at side 5 s -> move a lot (fast flicks too) -> rest 5 s
python glovesense.py latency
python glovesense.py live                           # use it ~1 min, then close the window (saves the live latency)
python ../testing/handMotion/hand_tracker.py analyze --still still.csv --motion motion.csv
python glovesense.py protractor
```
Everything lands in `app/results/` (`results.md`, figures, `protractor.md`).
`results.md` now says `CLIPPED` next to the gyro peak if the sensor maxed out.

## Training your own finger model (on this machine)
Uses the fingerMotion recorder and models unchanged; data goes to `app/finger_data/`, models to `app/models/` (both gitignored).
```
python finger_record.py session single --subject gavin --speeds med --reps 5   # each finger alone (15 takes)
python finger_record.py session all    --subject gavin --speeds med --reps 5   # all fingers together (3 takes)
python finger_record.py session hand   --subject gavin --reps 5                # still + hand-only moves (16 takes)
python train_fingers.py --subject gavin                                        # scores + saves the model
python glovesense.py live --fingers trained
```
Follow the beeps (high beep = start of a rep), always start and end with relaxed fingers. No webcam on a Mac
(the recorder's camera code is Windows-only), so the labels come from the beeps.

## Sharing data and models (`../shared/`, committed to git)
`app/finger_data/`, `app/models/` and `testing/fingerMotion/data/` stay private (gitignored). Publish what's worth
sharing into **your own folder** (`shared/jayzs/` or `shared/gavin/`, details in [../shared/README.md](../shared/README.md));
recordings are gzip-compressed (a full session is ~20 MB, a model ~4 MB) and load as they are:
```
python ../shared/share.py data --owner gavin --subject gavin --tags main --from finger_data
python ../shared/share.py model --owner gavin models/fingers_gavin.joblib --note "what it was trained on"
python ../shared/share.py list
python train_fingers.py --subject jay --data ../shared/jayzs/data   # train from your partner's shared recordings
python glovesense.py live --fingers trained                         # no local model -> latest published shared one
```
Model files are Python pickles: only load ones from your partner, and they need the same scikit-learn version
(pinned in `requirements.txt`; the version is also noted in each model's `.json`).

**Using the fingerMotion recordings** (on the PC that recorded them, webcam labels included):
```
python train_fingers.py --subject jay --data ../testing/fingerMotion/data
python glovesense.py live --fingers trained                        # which finger moves
python glovesense.py live --fingers trained --finger-mode integrate  # also hold how far it curled (try it if stage 3 scores beat "predict-0")
```
`train_fingers.py` makes the "mix" model by default (`fingers_<subject>_mix.joblib`, ~33 MB): extra trees decide if a
finger moves; extra trees + logistic regression on how the axes move together over the last 1.5 s decide which one
(`../experiments/12_overnight/SUMMARY.md`). `--model trees` makes the previous model, `--model boost` the earlier one
(`../experiments/07_model_changes`). Retraining overwrites the file of the same name, and the result becomes the app's
default; add `--out <file>` to save it somewhere else instead.
Only recordings made at 416/s are used (the live app's rate). The newest model in `app/models/` is used unless you pass
`--finger-model models/fingers_jay.joblib`. The person wearing the glove should be the one whose data trained it.
With `--fingers trained`, keep hand and fingers still for about 3 s after the start, and again after pressing space:
the model waits 1 s for the hand to settle, then learns what "still" looks like, and everything is measured against that.
If moving your hand sets the fingers off, add `--finger-confidence 0.6` (stricter: `0.7`). It misses more real finger
movements in return (numbers: `../experiments/10_hand_data/stricter.md`; measured with the previous extra-trees model, whose
finger-or-not step the mix model shares).

## The finger model hookup (for the fingerMotion side)
`--fingers model` loads `testing/fingerMotion/live.py`, which should contain:
```python
class FingerPredictor:
    def __init__(self, fs: float):
        ...  # load the saved model file here
    def predict(self, window):
        ...  # window: numpy array (N, 6) = last 0.5 s of samples: aX aY aZ (g), gX gY gZ (deg/s), at fs Hz
        return [thumb, index, middle, ring, pinky]   # each 0 (curled) .. 0.5 (rest) .. 1 (open)
```
It runs in the pipeline's finger worker every 0.1 s of samples (add a `dt=None` argument to receive the sample time
since the last call). Until it exists, use `live` (keyboard fingers), `--fingers detect` or `--fingers trained`.

## Notes
- Wear the board on the back of the hand with the USB toward the wrist, metal side up OR down - the drawing works out
  which from the 2 s still start (`--mount auto`): hand flat (e.g. palm down on the table) tells which side faces up,
  arm hanging at your side tells which way the fingers point. If it's still drawn wrong, press `m` to cycle.
- Position comes from double-integrating the accelerometer, so it runs away within seconds (the slides' "5 cm in ~5 s").
  The live view therefore starts with orientation only (hand stays in the middle, turns with you). Press `t` to show
  position: it shows movements and then eases back to the middle (`--spring 1.0` s). `--free-position` shows the raw drift.
- If `check` reports lost samples, lower the rate: `python glovesense.py --rate 208 live`.
