# GloveSense app: hand + fingers from one board

One XIAO MG24 Sense on the back of the hand, running the **fingerMotion firmware**.
This folder only *uses* the code in `testing/` and doesn't change it:

```
board (fingerMotion firmware, 416 samples/s, gyro ±1000 deg/s)
   │ USB
glove.py ──► hand tracker (testing/handMotion/hand_tracker.py)  → hand angle + position
         └─► finger source (fingers.py)                          → 5 finger values, 0 curled .. 1 open
                       │
               glovesense.py live → 3D hand on screen
```

## Setup (once)
1. Arduino IDE: open `testing/fingerMotion/firmware/imu_stream/imu_stream.ino`, board **XIAO MG24 (Sense)**, upload. Close the Serial Monitor.
2. Terminal, from the repo folder:
   ```
   cd app
   python3 -m venv .venv
   source .venv/bin/activate          # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

## Commands (run inside `app/`)
| command | what it does |
|---|---|
| `python glovesense.py check` | is the board talking? should end with `RESULT: OK` (board lying still) |
| `python glovesense.py live` | 3D hand. Hold still 2 s at your side first. Keys: space re-center, 1-5 curl a finger, o open, f fist, r rest, q quit |
| `python glovesense.py live --fingers detect` | fingers turn red when the finger-motion detector fires (keep the hand itself still) |
| `python glovesense.py live --fingers model` | fingers driven by the trained model (needs `testing/fingerMotion/live.py`, see below) |
| `python glovesense.py latency` | USB round trip -> `results/latency.json` |
| `python glovesense.py record -o still.csv -s 120` | raw samples (104/s) for the hand tracker's analysis |
| `python glovesense.py protractor` | guided 0 / 45 / 90 / 0 deg test -> `results/protractor.md` |

Add `--port fake` to any command to try it without the board. Use `--port /dev/cu.usbmodemXXXX` (Mac) or `--port COM5` (Windows) if auto-detect fails.
Use `live --left` for a left hand.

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

**Using the fingerMotion recordings instead** (e.g. on the PC that recorded them, webcam labels included):
```
python train_fingers.py --subject jay --data ../testing/fingerMotion/data
python glovesense.py live --fingers trained                        # which finger moves
python glovesense.py live --fingers trained --finger-mode integrate  # also hold how far it curled (try it if stage 3 scores beat "predict-0")
```
Only recordings made at 416/s are used (the live app's rate). The newest model in `app/models/` is used unless you pass
`--finger-model models/fingers_jay.joblib`. The person wearing the glove should be the one whose data trained it.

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
It is called about 10 times a second. Until it exists, use `live` (keyboard fingers) or `live --fingers detect`.

## Notes
- Wear the board flat on the back of the hand, metal side up, USB toward the wrist. The drawing lines itself up
  automatically from the 2 s calibration with the arm hanging at your side (`--mount auto`); if the hand is flat
  instead (e.g. resting on the table for the finger model) it assumes metal side up, USB toward the wrist. If you wore the board
  face-down, press `m` once (`auto-facedown`). Re-center (space) only with the arm hanging at your side.
- Position comes from double-integrating the accelerometer, so it runs away within seconds (the slides' "5 cm in ~5 s").
  The live view therefore starts with orientation only (hand stays in the middle, turns with you). Press `t` to show
  position: it shows movements and then eases back to the middle (`--spring 1.0` s). `--free-position` shows the raw drift.
- If `check` reports lost samples, lower the rate: `python glovesense.py --rate 208 live`.
