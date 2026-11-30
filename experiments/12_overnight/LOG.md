# Overnight run: experiment log (every experiment, including the ones that failed)

Starting state: commit `65008c6`, working tree clean. App default model `app/models/fingers_jay_trees5.joblib`.
The app picks the newest file in `app/models/` as its default, so nothing new is saved there.
A snapshot of every file under `testing/fingerMotion/data`, `shared/`, `app/models`, `app/eval_runs` (name, size,
time) was taken before starting, to prove at the end that none changed.

## Blocked or skipped
(nothing yet)

## Experiments

### E1 baseline, noise, and the pose-drift idea (`e1_baseline_and_pose.py`)
- Current model on the harness, 3 seeds: top1 0.479 / 0.471 / 0.471, F1 0.473 / 0.467 / 0.464. **Noise: about +-0.008
  top1, +-0.005 F1.** Differences smaller than ~0.02 mean nothing. Per session `main` is the hardest (0.37), `day3` 0.57.
- **Hypothesis (live collapse comes from the hand drifting away from the pose in the still reference): NOT supported.**
  A 10-degree shift after the still start costs only ~0.04 top1. Removing the gravity-mean features, high-passing, or
  using a trailing reference did not make it more robust (all within noise, none better than current).
- Band power alone is clearly worse (0.39) and gives many more hand-only false alarms (0.64 vs 0.41).

### E2 richer features (`e2_features.py`)
- **`cov` (per-band covariance between the 6 axes, log-matrix) is the first real gain:** current+cov top1 0.479 -> 0.574,
  F1 0.473 -> 0.515, better on all three sessions (main 0.37 -> 0.51, day2 0.50 -> 0.63, day3 0.57 -> 0.59), also under
  the pose shift (0.435 -> 0.528). cov alone scores 0.539 but has many more hand-only false alarms (0.71 vs 0.41), so the
  older features are still needed for rejecting hand motion.
- **Failed:** random filters (`rocket`) alone 0.34; adding them to current made it worse (0.44). Likely too many noisy
  inputs for the trees to choose from.

### E3 variations of the between-axis features (`e3_cov_variants.py`)
Added to the current features (top1, was 0.479; cov was 0.574):
- **cov over the last 1 s instead of 0.5 s: 0.619** (F1 0.534, take_top1 0.75; all 3 sessions up). Uses only past samples.
- cov8 (8 bands) 0.572, whitened by the still covariance 0.572, with time lags 0.587, last 0.25 s 0.537, 3 bands 0.547.
- **Failed:** cross-spectrum with imaginary parts 0.528 (worse than plain cov; too few frequency bins per band in 0.5 s).
- Combinations did not beat cov_long alone.
Caveat noted: takes repeat one finger throughout, so a longer history may look better here than with quick finger changes.

### E4 how much history (`e4_history.py`)
- current + cov over the last N s: 0.75 s 0.608, 1 s 0.619, **1.5 s 0.648**, 2 s 0.629, 3 s 0.636. Flat from 1.5 s on.
  current + time-lagged cov over 1.5 s: 0.655 (but more still false alarms, 0.36 vs 0.28).
- Dropping old features raises still / hand false alarms a lot (still 0.38-0.46): the old ones matter for "is it a finger".
- Cost: hand-only false alarms 0.41 -> 0.48. Next: let the old features decide IF, the new ones WHICH.

### E5 split the two decisions (`e5_gate_split.py`) - new onset score = first 1.5 s of movement only
- current: top1 0.479, onset 0.458, handFP 0.41, stillFP 0.28, rot 0.435.
- **C** gate=current features, fingers=current+cov_h1.5: 0.648 / onset 0.570, false alarms back to 0.41 / 0.28.
  (Same features for all stages, A: same top1 but handFP 0.48.) **The split removes the cost.**
- **D** fingers=current+cov_h1.5+covlag_h1.5: 0.655, onset 0.579, rot 0.627.
- **E** fingers=shape+cov_h1.5+covlag_h1.5 (no band/signed): 0.661, onset 0.584, rot 0.628.
- **G** = C + 2 rotated copies of the training takes: 0.661, onset 0.602, rot 0.618, handFP 0.40.
- The gain also appears in the onset score, so it is not only from the history filling up with the same finger.

### E6 classifier for the finger stage (`e6_models.py`), features E, stage 1 unchanged
top1 / onset / rot: ET-100 0.661/0.584/0.628; ET-300 leaf 3 0.678/0.596/0.644; RF 0.660/0.600/0.621;
**logistic C=0.003 0.687/0.564/0.683** (take_top1 0.84; `main` 0.69 vs ET 0.56); logistic C=0.03 0.656;
MLP 0.662/0.568/0.651. **Worse:** SVM 0.632, gradient boosting 0.621, LDA 0.553.
Trees and logistic regression are strong on different sessions -> try averaging them.

### E7 averaging models (`e7_ensembles.py`)
- logistic C=0.001 alone 0.687; **average of ET + logistic (features E): top1 0.705, onset 0.596, F1 0.574, take 0.80**;
  with ET-300: 0.708; with MLP too: 0.690; features H (band+signed too): 0.710; + rotation augmentation: 0.706 / onset
  0.608. All the averages are within noise of each other, and clearly above current (0.479).

### E8 averaging the last k decisions (`e8_smoothing.py`)
- **Failed for the new model:** top1 flat (0.705 -> 0.706 at k=10), onset worse (0.596 -> 0.52), and still false alarms jump
  0.28 -> 0.44 (k=5) / 0.62 (k=20) because "moving" lingers after the movement. It helps the current model's top1 a
  little (0.48 -> 0.56 at k=20) at the same cost. Next: average only the finger probabilities, not the gate.

### E9 per-wearing calibration (`e9_calibration.py`; scored on the other takes of the test session)
- new model: none 0.681 / onset 0.579; + 1 take per finger x1 0.731, **x5 0.746 / 0.655**, x20 0.741; trained on ONLY the
  5 calibration takes 0.694. current model: none 0.479, x5 0.551, only calibration 0.351.
- Gain is mainly on `main` (0.67 -> 0.81) and day2 (+0.06); day3 unchanged (it has only 2 test takes per finger).
- Caveat: calibration and test takes come from the same sitting.

### E10 (`e10_fingersmooth_and_data.py`)
- **Failed:** averaging only the finger probabilities: top1 flat (0.702-0.706), onset down (0.557 -> 0.522). No smoothing.
- Training sessions: without `main` 0.553 (day2 drops 0.76 -> 0.40: `main` is what day2 learns from), without day3 0.656,
  without the hand sets day4/5 0.698 (but more still false alarms). **More sessions help; none should be dropped.**

### E11 first neural networks (`cnn.py`, CPU, 12 epochs fixed in advance, 2 seeds, stage 1 = extra trees)
- **conv net alone: top1 0.734, onset 0.598, take 0.86, F1 0.673, exact 0.62** (main 0.65, day2 0.79, day3 0.76).
- **conv blended with E7's ET+logistic: top1 0.773, onset 0.661, F1 0.670.**
- spatial (filter-and-power) net alone 0.612, blend 0.725.
- Installed PyTorch 2.14.1+cu130 into `experiments/12_overnight/.venv` (RTX 3080 Laptop GPU) to explore faster.

### E12 network settings (`e12_net_settings.py`; sessions main/day2/day3; blend = with E7's ET+logistic)
Same settings twice: 0.738 and 0.753 (blend 0.772 / 0.782): **GPU run-to-run noise about +-0.015.**
- Helps (blend top1): 24 epochs 0.803, rotation 45 deg 0.795 (best onset 0.686), 2.5 s history 0.793, width 2 0.787.
- Needed: history (0.5 s -> 0.725) and rotation augmentation (none -> 0.751).
- No clear change: time masking, mixup, 5 Hz high-pass, residual net, still-level input (but onset 0.696).
- **Worse:** width 0.5, 6 epochs, learned stage-1 head used as the gate (0.685), spatial filter-power net (0.62).

### E13 combining (`e13_net_combine.py`) - blend = with ET+logistic
N1 (24 epochs, rotation 45, width 1.5): 0.797, onset 0.720 | blend 0.822, onset 0.731. N2 (N1, 2.5 s history): 0.817 /
blend 0.838 but onset 0.699. N3 (N1, still-level input): 0.762. N4 (+time mask) 0.799, N5 (40 epochs) 0.801: no better.
avg N1+N2+N3 0.828, + ET/logistic **0.842**. Tuning stopped here: further gains are the size of the run-to-run noise.

### Shortlist, fixed before confirmation
current design | ET+logistic (E7) | N1 | N1 + ET/logistic | N1+N2+N3 + ET/logistic

### E14 confirmation (`confirm.py`)
- Sanity: N1 trained with random finger names scores **0.202** on true names (guessing 0.20): no sign of leakage.
- **Gavin** (never used for choosing; leave one of 3 mounts out; top1 / onset / F1): current design 0.462 / 0.477 / 0.420;
  ET+logistic 0.804 / 0.806 / 0.725; N1 0.843 / 0.877 / 0.780; N1+ET/logistic 0.878 / 0.894 / 0.813;
  N1+N2+N3+ET/logistic 0.895 / 0.909 / 0.827. The gain holds on another person.

### Final check on the three live camera-test runs - rules written BEFORE running it
Same five models, each trained on all of jay's usable takes (main, day2-day5). Scored against the INSTRUCTION (camera
ignored), windows from 1.2 s after each instruction starts. All models share the same stage 1 (current design).
Reported: (a) top1 = in single-finger instructions, windows where stage 1 says finger: how often the most probable
finger is the asked one, averaged over fingers; (b) per instruction, the finger with the highest summed probability:
how many of the 15 (5 fingers x 3 runs) are right; (c) index-while-hand-moves: share naming index as most probable;
(d) all-fingers instruction: average number of fingers named. Guessing: (a) 0.20, (b) 3 of 15. The current model is
computed the same way (offline features), so all rows are treated alike. Run once; no changes afterwards.

### E15 final live check (`final_live.py`, run once, rules above)
| model | top1 | instructions right | index+hand | recorded-session top1 |
|---|---|---|---|---|
| current design | 0.246 | 4/15 | 0.89 | 0.48 |
| ET + logistic (E7) | **0.506** | **9/15** | 0.71 | 0.71 |
| N1 network | 0.440 | 7/15 | 0.59 | 0.80 |
| N1 + ET/logistic | 0.472 | 8/15 | 0.70 | 0.82 |
| N1+N2+N3 + ET/logistic | 0.462 | 8/15 | 0.63 | 0.84 |
- All new models roughly double the current one live. **The network's lead on recorded sessions did NOT carry over** (it
  favours thumb: thumb 0.99, others 0.04-0.57). Middle finger is bad for every new model (0.00-0.23). All-asked: still
  ~1 finger named (ET+logistic 1.44).
- 15 instructions: differences among the new models are not meaningful. Choosing ET+logistic for the app is a practical
  call (no PyTorch, simplest) made AFTER seeing this table, so it needs a fresh live test.

### E16 the candidate inside the app (`verify_app.py` -> app_check.md)
Built as `train_fingers.py --model mix`; model saved in `experiments/12_overnight/models/` (NOT app/models, so the default
is unchanged). Shared feature code equals the experiment's exactly. Live predictor vs offline: 99.1% agreement; 13 ms per
prediction; full pipeline replay: 0 lost, 0 skipped, 17 ms median. Webcam test tool runs with it (fake board and camera).
Unseen sessions through the predictor: F1 0.461 -> 0.577, right finger among named 49% -> 76%. Live runs: asked finger
among named 20% -> 47%, instructions right 2/15 -> 7/15, same false alarms; middle 0%.
- Script slips fixed on the way (my own check script only): wrong file pattern, wrong replay call.

## Stopped here
No further worthwhile idea that these recordings can judge: more tuning on the same three sessions would be noise, and the
remaining gap is between recordings and live use, which needs new recordings / new live tests.
