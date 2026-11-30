# 09: rejecting hand movement with slower motion features

Slow features: the 2 s ending with each 0.5 s window. Windows from 3 s into each test take. 'Hand-only' = windows during the movement in takes where only the hand moved. Regenerate: `python experiments/09_hand_rejection/run.py`.

**How to read it:** raising a threshold trades real detections for fewer false ones, so each method is set to the same hand-only false rate, and what counts is how many real finger windows it keeps. A is the control. AUC: 0.5 = coin flip, 1.0 = perfect. (Thresholds are set on the test takes here, to compare methods; a live app would have to fix one in advance.)

## Primary: jay main <-> day2, usable takes (mean of both directions)

The current model as it decides now: flags **28%** of hand-only windows, 88% of finger windows, 76% of finger-while-hand-moves, 82% of gesture windows (gestures: day2 only).

| method | AUC finger vs hand-only (hand still) | **AUC finger-while-hand-moves vs hand-only** | kept at 20% hand-only false: finger / finger+hand | kept at 10% hand-only false: finger / finger+hand | still flagged (at 20%) |
|---|---|---|---|---|---|
| A. current model, higher confidence required (control) | 0.92 | **0.83** | 88% / 71% | 81% / 57% | 35% |
| B. slow features added to the first stage | 0.92 | **0.85** | 89% / 74% | 83% / 59% | 39% |
| C. veto: current score x (1 - 'only the hand is moving', from slow features) | 0.96 | **0.85** | 94% / 74% | 91% / 63% | 55% |
| D. second opinion: current score x 'finger, not just hand' (fast + slow features, trained on moving windows) | 0.97 | **0.85** | 95% / 74% | 92% / 65% | 65% |
| E. slow features only as the first stage | 0.96 | **0.81** | 93% / 67% | 89% / 60% | 70% |

- test `day2` (takes: finger 50, finger+hand 4, gesture 10, hand 2, rest 1; test windows: finger 5066, finger+hand 407, hand 198, gesture 1192, still 2106). Finger-while-hand-moves AUC: A 0.97, B 0.97, C 0.98, D 0.97, E 0.94
- test `main` (takes: finger 53, finger+hand 7, hand 5, rest 1; test windows: finger 5512, finger+hand 713, hand 495, still 2166). Finger-while-hand-moves AUC: A 0.70, B 0.73, C 0.72, D 0.73, E 0.68

## Sensitivity: the same with every take, rejected ones included

The current model as it decides now: flags **54%** of hand-only windows, 86% of finger windows, 79% of finger-while-hand-moves, 84% of gesture windows (gestures: day2 only).

| method | AUC finger vs hand-only (hand still) | **AUC finger-while-hand-moves vs hand-only** | kept at 20% hand-only false: finger / finger+hand | kept at 10% hand-only false: finger / finger+hand | still flagged (at 20%) |
|---|---|---|---|---|---|
| A. current model, higher confidence required (control) | 0.87 | **0.77** | 81% / 59% | 73% / 42% | 25% |
| B. slow features added to the first stage | 0.89 | **0.80** | 83% / 64% | 79% / 50% | 28% |
| C. veto: current score x (1 - 'only the hand is moving', from slow features) | 0.93 | **0.79** | 89% / 62% | 86% / 52% | 39% |
| D. second opinion: current score x 'finger, not just hand' (fast + slow features, trained on moving windows) | 0.95 | **0.79** | 91% / 63% | 87% / 47% | 45% |
| E. slow features only as the first stage | 0.94 | **0.71** | 90% / 54% | 87% / 45% | 64% |

- test `day2` (takes: finger 54, finger+hand 10, gesture 12, hand 5, rest 1; test windows: finger 5621, finger+hand 1016, hand 496, gesture 1390, still 2518). Finger-while-hand-moves AUC: A 0.88, B 0.90, C 0.91, D 0.90, E 0.73
- test `main` (takes: finger 54, finger+hand 10, hand 5, rest 1; test windows: finger 5698, finger+hand 1018, hand 495, still 2237). Finger-while-hand-moves AUC: A 0.66, B 0.70, C 0.68, D 0.69, E 0.70

## Second person: gavin, leave one `hand-1` take out (mounts used as extra training data)

takes: finger+hand 10, hand 5, rest 1; test windows: finger+hand 1010, hand 490, still 541. Easier than the tests above: the model has seen this mounting. Scores from the separately trained folds are pooled before thresholds are set.

The current model as it decides now: flags **43%** of hand-only windows, 95% of finger-while-hand-moves windows.

| method | AUC finger vs hand-only (hand still) | **AUC finger-while-hand-moves vs hand-only** | kept at 20% hand-only false: finger / finger+hand | kept at 10% hand-only false: finger / finger+hand | still flagged (at 20%) |
|---|---|---|---|---|---|
| A. current model, higher confidence required (control) | - | **0.94** | - / 89% | - / 84% | 11% |
| B. slow features added to the first stage | - | **0.96** | - / 93% | - / 89% | 11% |
| C. veto: current score x (1 - 'only the hand is moving', from slow features) | - | **0.95** | - / 93% | - / 88% | 13% |
| D. second opinion: current score x 'finger, not just hand' (fast + slow features, trained on moving windows) | - | **0.95** | - / 92% | - / 86% | 14% |
| E. slow features only as the first stage | - | **0.71** | - / 54% | - / 45% | 14% |
