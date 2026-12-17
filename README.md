# GloveSense

Hand and finger tracking from **one motion sensor on the back of the hand**, as a low-cost alternative to a hand-held
VR controller. A Seeed XIAO MG24 Sense (accelerometer + gyroscope) streams over USB to a laptop, which shows a live 3D
hand: how the hand is turned, and, using machine learning, which finger moved.

This is a student project (UC Merced). Finger identification is experimental: see [Results](#results-and-limits).

---

## Using it

### What you need
- A **Seeed XIAO MG24 Sense** and a USB cable, strapped to the **back of the hand**, cable toward the wrist.
- Python **3.11 or newer**.
- Optional, for recording labels and live scoring: a webcam (those scripts are Windows only).

No board yet? Everything in the app also runs with `--port fake`.

### 1. Flash the board
1. Arduino IDE → Preferences → Additional boards manager URLs:
   `https://siliconlabs.github.io/arduino/package_arduinosilabs_index.json`
2. Boards Manager: install **Silicon Labs**, then select **Seeed Studio XIAO MG24 (Sense)**.
3. Library Manager: install **Seeed Arduino LSM6DS3**.
4. Upload [`testing/fingerMotion/firmware/imu_stream/imu_stream.ino`](testing/fingerMotion/firmware/imu_stream/imu_stream.ino).
5. Close the Serial Monitor.

### 2. Install the app

```powershell
# Windows
git clone <this repository>
cd IOT_Project\app
.\setup.cmd
```

```sh
# macOS / Linux
git clone <this repository>
cd IOT_Project/app
sh setup.sh
```

### 3. Run it
On Windows use `.\run.cmd`; on macOS / Linux use `./run.sh`.

```powershell
.\run.cmd --port fake live                 # try it with no board
.\run.cmd check                            # is the board talking? (keep it still)
.\run.cmd live                             # 3D hand; fingers from keys 1-5
.\run.cmd live --fingers trained           # 3D hand; fingers from a trained model
.\run.cmd live --table                     # track the hand sliding on a table
```

Hold still for about 3 seconds at the start. In the window: **Space** re-centres, **m** fixes a wrongly drawn hand,
**t** shows position, **k** calibrates the fingers (or cancels), **q** quits.

**About the finger model:** a model works best for the person whose data trained it. A fresh clone only has the older
models published in [`shared/`](shared/README.md), so train your own for the current design.

### 4. Train your own finger model
Without a webcam (labels come from beeps; run inside `app/` with its virtual environment):

```sh
python finger_record.py session single --subject yourname --speeds med --reps 5
python finger_record.py session all    --subject yourname --speeds med --reps 5
python finger_record.py session hand   --subject yourname --reps 5
python train_fingers.py --subject yourname
python glovesense.py live --fingers trained
```

On Windows the environment's Python is `app\.venv\Scripts\python.exe`; on macOS / Linux, `app/.venv/bin/python`.

### 5. Webcam tools (Windows)
These record camera labels, score live tests and make side-by-side demo videos.

```powershell
cd testing\fingerMotion
.\scripts\0_setup.cmd
.\.venv\Scripts\python.exe -m pip install -r ..\..\app\requirements.txt   # needed by the live test and demo
.\scripts\find_camera.cmd            # find your camera number, then set it in scripts\config.cmd
.\scripts\2_calibrate_camera.cmd     # once per person / camera position
.\scripts\3_record.cmd single day1   # guided recording
.\scripts\6_camera_eval.cmd          # guided live test, scored with the camera
.\scripts\7_demo.cmd                 # record your hand next to the 3D hand (press v)
```

Also set your name as `SUBJECT` in `scripts\config.cmd`.

> **Privacy:** recording and live tests save camera video by default (`SAVEVIDEO=0` in `scripts\config.cmd` turns it
> off). Videos, your recordings and your models stay on your computer; Git ignores them. Only what you publish with
> `shared/share.py` is committed.
>
> **Model files are Python pickles.** Only load `.joblib` files from people you trust.

More detail: [app guide](app/README.md), [recording guide](testing/fingerMotion/README.md).

---

## How it was made

### Why the back of the hand
We wanted **one sensor per arm** to do both jobs: hand position and fingers. A sensor on the forearm is closer to the
finger muscles but cannot tell how the wrist is bent, so the board sits on the hand. The tendons that straighten the
fingers pass under that spot; we expect the sensor to feel their movement along with vibration from the hand's own small
muscles, though we did not isolate which matters most.

We tested five mountings. Re-strapping the same way carried over well; flipping the board or moving it to the wrist did
much worse.

### Pipeline

```mermaid
flowchart LR
  A["IMU, 416 Hz<br/>accel + gyro"] --> B["USB + reader thread"]
  B --> C["Hand tracker<br/>Madgwick filter, zero-velocity updates"]
  B --> D["Stage 1: still / finger / other<br/>104 features"]
  D -->|finger| E["Stage 2: which finger<br/>655 features"]
  C --> F["Live 3D hand (OpenGL)"]
  E --> F
```

- **Sampling:** 416 Hz setting (about 432 samples/s measured), ±4 g, ±1000 °/s. Finger vibrations are much faster than
  hand motion.
- **Features:** 0.5 s windows every 0.1 s, relative to a "still" reference learned at start-up. Stage 1 uses vibration
  energy, direction and shape. Stage 2 adds how the six sensor axes vary together over the last 1.5 s.
- **Models:** stage 1 is an extra-trees classifier. Stage 2 asks one yes/no question per finger and averages extra trees
  with logistic regression.
- **Threads:** the hand tracker and the finger model each get every sample, so a slow model never delays tracking.
- **Labels:** a webcam hand tracker (MediaPipe) during recording.

### Results and limits

| Goal | Target | Result |
|---|---|---|
| Did a finger move? | F1 > 0.8 | **0.84** (an energy threshold: 0.78) |
| Which finger? | F1 > 0.8 | **0.57** |
| How far did it curl? | NMSE < 0.05 | 0.58, not met |
| Hand tilt error | < 5° | 0.3–1.7° |
| Sensor-to-screen delay | < 50 ms | ~12 ms on a Mac; ~110 ms on our Windows laptop |

Finger scores are on recording sessions the model never trained on. Design choices were made on those sessions, so they
are optimistic. In three live tests with one user, the requested finger was named **56%** of the time (previous model:
31%), counting moments the camera also saw it move.

Known limits:
- Data from two people, mostly repeated, timed movements.
- Moving all five fingers together is not recognised reliably.
- A model trained on one person did no better than guessing on the other.
- Position from an accelerometer drifts within seconds, so the view re-centres at rest.
- The camera used for labels makes mistakes too.
- Per-wearing calibration and the curl estimate (`--finger-mode position`) have not been measured live.

### What we tried
Sample rates, window lengths, feature sets, several classifiers and small neural networks, a tuned threshold detector,
mounting positions, and many things that did not work. Each decision and its evidence is in the
[experiment log](experiments/README.md).

### Repository layout

| Folder | Contents |
|---|---|
| [`app/`](app/) | the live application, training, calibration and demo recorder |
| [`testing/fingerMotion/`](testing/fingerMotion/) | firmware, recorder, signal analysis, features |
| [`testing/handMotion/`](testing/handMotion/) | hand orientation and position tracker |
| [`experiments/`](experiments/) | one folder per experiment, plus the decision log |
| [`shared/`](shared/) | recordings and models we chose to publish |

### Team
- **Gavin Alfaro:** hand tracker, combined app, mounting and hand-motion studies.
- **Mariyon Laurent:** finger sensing: firmware sampling, recording and labels, features and models, live testing.

An AI coding assistant (Anthropic's Claude) wrote or helped write much of the code, ran experiments and analyses, and
helped draft documentation. The authors are responsible for the content.
