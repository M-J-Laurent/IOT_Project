# 14: improving stage 3 ("how far did the finger move?"), existing recordings only (2026-11-30)

Sessions `main`, `day2`, `day3` (the ones with camera answers). Each is tested by a model trained on the other two.
NMSE: squared error / variance of the answers (1 = no better than saying the average; goal < 0.05).
**One result (section 6) is in the app as an optional mode; the default behaviour, the finger models and the presentation are unchanged.** Nothing here is tested live.

## 1. The answers stage 3 learns from have problems (`e1_labels.py`)
- The 0..1 camera scale is very uneven. "open to rest" stands for as little as 10 degrees (middle, `main`), "rest to
  curl" for up to 214. Windows reaching above rest make up 93-96% of the target's squared size.
- Camera against sensor timing per take: median -0.08 / -0.09 s (`main`, `day2`), -0.01 s (`day3`, recorded after the
  timing fix), with a wide spread.
- A "linear" target (one scale: angle / the finger's rest-to-curl range, single-frame glitches removed) avoids the first.
  **A different target is a different question: its scores are not comparable with the old 0.58.**

## 2. Re-timing the answers: no model gain shown (`e2_targets.py`, `e3_referee.py`)
Re-timing every take lowered the error from 0.49 to 0.38, but it changes the test answers too. Judged on `day3`'s
untouched answers, training on re-timed older sessions was no better (0.57 -> 0.60; linear 0.56 -> 0.57).
**So re-timing is not used below.**

## 3. Predicting the change in a window (`e4_models.py`, `e5_cnn.py`, `e6_confirm.py`; linear target as recorded)
| model | main + day2 (used to choose) | day3 (not used to choose) |
|---|---|---|
| current kind (boosting, 88 features) | 0.49 | 0.56 |
| best of the other feature/model combinations (extra trees, +timing-within-window) | 0.47 | - |
| **network on the raw 0.5 s window**, rotated training copies | **0.34** | **0.52** |

Trained on shuffled answers: 1.07 (no leak seen). A cheat knowing the true direction and saying the average size:
0.44 / 0.48 / 0.28 on main / day2 / day3, so the network learns something about size on the first two, not on `day3`.

## 4. What the 3D hand would show: adding up changes fails (`e7_position.py`)
Position error over whole takes (NMSE, main / day2 / day3), stage 2 choosing the fingers:
never move 1.20 / 1.18 / 1.06; preset bend (app default) 2.07 / 1.60 / 5.12; adding up boosting 2.08 / 1.63 / 2.66;
adding up the network 1.83 / 1.52 / 4.27. **All are worse than never moving** (also with the true fingers).
The preset bend is an on/off indicator, not meant as a position.

## 5. Estimating the position directly works better (`e8_direct.py`)
Same network, asked for the position at the end of the window. NMSE (error as share of full curl), main / day2 / day3:

| shown | main | day2 | day3 |
|---|---|---|---|
| never move | 1.20 (28%) | 1.19 (34%) | 1.06 (20%) |
| direct, only while stage 2 picks the finger, 0.3 s average (**as an app would**) | 0.95 (26%) | 0.90 (29%) | 0.81 (18%) |
| direct, not gated (**assumes we know which finger the take moved**) | 0.61 (21%) | 0.63 (26%) | 0.71 (17%) |

First method here that beats "never move" in all three sessions. Limits:
- The gated gain, the realistic one, is modest. The ungated score is only on fingers the take was meant to move; what it
  would show on the other fingers was not measured, so it can't be used as it is.
- All takes are paced, repeated movements. Held positions, free movement and pairs of fingers are untested; the network
  may rely on the typical shape of these repetitions.
- The "never move" error differs by session, so compare within a column.
- Far from the goal of 0.05.

## 6. All five fingers, so the others stay put (`e9_all_fingers.py`)
NMSE over all five fingers; reference = camera for the fingers meant to move, rest for the others. Network used alone
(no help from stage 2), 0.3 s average. "off rest" = how far fingers that shouldn't move are shown from rest (share of
a full curl). main / day2 / day3 (day3 has no hand-only takes):

| trained to | NMSE | others off rest | hand-only/still takes off rest |
|---|---|---|---|
| never move | 1.05 / 1.05 / 1.01 | 0% | 0% |
| A: only the moving fingers (section 5) | 1.27 / 1.06 / 3.88 | 14-16% | 21% / 30% |
| B: all five, others at rest | 0.76 / 0.74 / 0.86 | 3% | 16% / 15% |
| **C: B + still and hand-only takes** | **0.74 / 0.76 / 0.85** | **3-4%** | **1.6% / 2.1%** |
| D: C with the camera's answer for every finger | 0.75 / 0.82 / 1.11 | 4-6% | 1.6% / 2.4% |

C chosen on main + day2 (ties B on NMSE, far steadier in hand-only takes); day3 agrees. Showing it only on stage 2's
fingers is worse on main and day2 (0.88 / 0.86) and slightly better on day3 (0.80).
**The catch** (`e10_export.py`): on the moving finger it shows only **0.41 / 0.36 / 0.25** of the camera's movement size
(correlation 0.53 / 0.55 / 0.65). It plays safe, so the hand moves visibly less than the real one.

## 7. In the app (`e10_export.py`, `e11_app_check.py`)
`--finger-mode position` (live view and demo recorder) with `app/models/curl_jay.npz` (variant C on all three sessions
plus the still / hand-only takes of main, day2, day4, day5; gitignored). Runs with numpy (`app/curl_net.py`), no
PyTorch: differs from PyTorch by at most 0.0002; through the app's predictor on day3 (model without day3) NMSE 0.85,
unmoved fingers 2.9% off rest; 18 ms median per update including the finger model. Calibration does not affect it.

## Next
1. Live check against the camera, with saved video, before any claim.
2. The shrunken movement: a display gain would look livelier but score worse; better answers (camera scale, video to
   check them) and more varied recordings are the real route.

Run: `e1`-`e4`, `e7`, `e9_prep`, `e11` with `app/.venv`; `e5`, `e6`, `e8`, `e9_all_fingers`, `e10` with `experiments/12_overnight/.venv` (PyTorch).
`e7` needs models trained without each session (`app/train_fingers.py --tags ... --out <folder>/without_<session>.joblib`).
Raw lines: `results.txt`, `e7_position.txt`, `e8_direct.txt`, `e9_all_fingers.txt`.
