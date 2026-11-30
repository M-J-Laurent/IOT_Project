# Overnight run: morning summary (2026-11-30)

**Status: finished.** Every experiment, including the failures: [LOG.md](LOG.md). Raw numbers: `results/results.jsonl`.

## Bottom line
- There is a **candidate finger model that is clearly better**, built into the app as an option. It is **not** the default.
- It roughly **doubled** how often the right finger was named when replaying your three live runs, but it is **still wrong
  about half the time**, and in those runs it **never recognised the middle finger**.
- It needs a **new live test** before you trust it or put a number on a slide.

**Update 2026-11-30:** after the fresh live test below, the candidate became the app's default
(`app/models/fingers_jay_mix.joblib`; `trees5` is still there) and `train_fingers.py` now builds it by default. The
sections below that call it "not the default" describe the end of the overnight run.

## Fresh live test (2026-11-30, after the overnight run; replaces "needs a new live test" below)
Three new camera-test runs (`app/eval_runs/20261130-083457`, `-084341`, `-084749`), not used to build or choose either
model. Scored against the instruction. One person, one morning; windows overlap, so they are not independent trials.

| both models on the same movements | current | candidate |
|---|---|---|
| Asked finger among those named, pooled (windows where the camera also saw it move) | 31% | **56%** |
| Same, each run | 26 / 25 / 42% | **48 / 63 / 56%** |
| Single-finger instructions, most-picked answer correct | 5 / 15 | **9 / 15** |
| Without run 2: asked finger / instructions | 34%, 4 / 10 | **52%, 6 / 10** |
| Per finger, pooled: thumb, index, middle, ring, pinky | 15, 56, 22, 35, 30% | **53, 82, 56, 43, 46%** |
| Finger reported: "keep still" / hand only | 0% / 19% | 0% / 19% |
| All-fingers instruction: windows naming 3 or more | 4% | 4% (all five: never) |

- In run 2 the hand moved a lot in the rest periods between instructions: finger reported in 44% of rest windows
  (6% and 17% in runs 1 and 3), the same for both models. Both runs-included and run-2-excluded rows agree.
- Single fingers vary a lot between runs (pinky 13 / 24 / 100%, middle 43 / 100 / 26%).
- **Still failing:** all five fingers together.

## What changed in the model
| part | current default (`trees5`) | candidate (`mix`) |
|---|---|---|
| Is it still / finger / other motion? | 100 extra trees (leaf 5), 104 inputs | **same design and inputs** |
| Which finger: inputs | the same 104 (88 older + 16 "shape") | **655**: the 16 shape + 639 new. The 88 older ones are no longer used here |
| Which finger: time looked at | last 0.5 s | shape: last 0.5 s; new inputs: **last 1.5 s** |
| Which finger: classifier, one yes/no per finger | extra trees | **average of** extra trees (same settings) and logistic regression (inputs standardized, C = 0.003) |

The 639 new inputs describe how the six sensor axes move *together* (log of their covariance matrix):
- 126: six frequency bands (1-4, 4-10, 10-25, 25-50, 50-100, 100-190 Hz) x 21 numbers each.
- 513: three bands (1-8, 8-35, 35-190 Hz) x 171, adding copies of the axes delayed by about 9 and 28 ms, which keeps
  information about which axis moves first.

Unchanged: 0.5 s window every 0.1 s, still reference at start, naming the likeliest finger when none passes 50%, the
experimental curl estimate, and the training recordings (`main`, `day2`-`day5`, 180 takes).

How the finger score on recordings built up (top1, guessing 0.20): 0.48 current -> 0.57 axes together (0.5 s) ->
0.65 over 1.5 s -> 0.66 delayed copies added, 88 older inputs dropped -> **0.71** logistic regression averaged in.
Giving the new inputs only to the "which finger" step stopped them from raising hand-motion false alarms (0.48 back
to 0.41). Tried in experiments but **not** in the candidate: rotated training copies, smoothing, calibration, neural
networks.

Side effect to watch for: with 1.5 s of history, it may be slower to switch from one finger to another. The recordings
repeat one finger per take, so they cannot measure this.

## Candidate vs current, through the app's own predictor ([app_check.md](app_check.md))
| | current design | candidate |
|---|---|---|
| Unseen session: mean finger F1 | 0.46 | **0.58** |
| Unseen session: exact set of fingers | 40% | **48%** |
| Unseen session: right finger is among those named | 49% | **76%** |
| Live runs: asked finger among those named | 20% (current default model) | **47%** |
| Live runs: instructions answered correctly (most picked) | 2 / 15 | **7 / 15** |
| Live runs: a finger reported during hand-only / still | 20% / 2% | 20% / 2% |
| Time per prediction (budget 100 ms) | | 13 ms (17 ms inside the pipeline, nothing skipped) |

Live runs, candidate, per finger: thumb 50%, index 90%, **middle 0%**, ring 48%, pinky 47%. Three runs only.

## On recorded sessions (whole session left out; top1 = most likely finger is right, guessing 0.20)
| model | top1, jay | top1, Gavin (never used to choose) | top1, live runs |
|---|---|---|---|
| current design | 0.48 | 0.46 | 0.25 |
| **candidate: trees + logistic on the new features** | 0.71 | 0.80 | **0.51** |
| small neural network | 0.80 | 0.84 | 0.44 |
| neural network blended with the candidate | 0.82 | 0.88 | 0.47 |
| three networks blended with the candidate | 0.84 | 0.90 | 0.46 |

- A check with random finger names in training fell to 0.20, so no sign that answers leak into the test.
- **The neural network looks best on recordings but that lead did not carry over to the live runs.** With 15 live
  instructions the differences between the new models mean nothing. I put the non-network one in the app because it is
  simplest and needs no PyTorch. **That choice was made after seeing the live numbers**, so they are not an independent
  test of it.
- **Do not quote 0.71-0.90 as live performance.**

## Things that did not work
Removing pose-dependent features (the live failure does not look like pose drift), random filters, cross-spectrum with
phase, averaging the last few decisions (raises false alarms while still), dropping older sessions from training, a
network deciding "is it a finger" itself, a "spatial filter" network, SVM, boosting and LDA for the finger choice.

## Promising, not built
**A short calibration each time you put the board on:** one take per finger added to training raised top1 from 0.68 to
0.75 on recordings (mostly on `main`; no gain on `day3`). Not tested live.

## Try it
Webcam test comparing old and new on the same movements, from `testing\fingerMotion`:
```powershell
.\scripts\6_camera_eval.cmd --live-model ..\experiments\12_overnight\models\fingers_jay_overnight_mix.joblib --config models\fingers_jay_trees5.joblib --config ..\experiments\12_overnight\models\fingers_jay_overnight_mix.joblib
```
3D view, from `app`:
```powershell
.\run.cmd live --fingers trained --finger-model ..\experiments\12_overnight\models\fingers_jay_overnight_mix.joblib
```
Keep still about 3 s at the start. Compare against the instructions; the camera is still not a reliable referee.
Run the webcam test 2-3 times.

Retrain it (the model file is not committed):
```powershell
cd app
.\.venv\Scripts\python.exe train_fingers.py --subject jay --data ..\testing\fingerMotion\data --tags main,day2,day3,day4,day5 --model mix --out ..\experiments\12_overnight\models\fingers_jay_overnight_mix.joblib
```

## Files
- Changed: `testing/fingerMotion/features.py` (new features), `app/finger_live.py` (keeps its own history, averages the
  two models), `app/train_fingers.py` (`--model mix`, `--out`), `app/tests/test_pipeline.py`, `shared/share.py`,
  `app/README.md`, `experiments/README.md`. New: `experiments/12_overnight/`.
- Not committed, kept on this PC: `experiments/12_overnight/.venv/` (PyTorch for the GPU, several GB; delete it when you
  no longer want to rerun the network experiments) and `models/`.
- Unchanged: recordings, camera-test runs, `shared/` data and models, every model in `app/models/`, and the app's default.
- Nothing was committed or pushed. The board and camera were not used.
