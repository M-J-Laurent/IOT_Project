# 10: more hand-movement data (day4, day5)

All 32 new takes rated good. Windows from 3 s into each test take. Models: 100 extra trees (the app's design). Finger-while-hand-moves labels come from the beeps (no camera on these takes). Regenerate: `python experiments/10_hand_data/run.py`.

## Test windows

- `day4`: takes: finger+hand 10, hand 5, rest 1; test windows: finger+hand 1030, hand 499, still 532
- `day5`: takes: finger+hand 10, hand 5, rest 1; test windows: finger+hand 1030, hand 500, still 532

## Decisions each model makes by itself (mean of day4 and day5)

### Trained on older sessions only

| model | hand-only flagged (want LOW) | finger while hand moves detected (want high) | still flagged (want low) |
|---|---|---|---|
| app model design | 49% | 93% | 18% |
| + slow features in stage 1 | 42% | 95% | 9% |
| + block when P(only the hand) >= 0.5 | 48% | 92% | 17% |

### Trained on older sessions + the other new day

| model | hand-only flagged (want LOW) | finger while hand moves detected (want high) | still flagged (want low) |
|---|---|---|---|
| app model design | 48% | 96% | 13% |
| + slow features in stage 1 | 43% | 97% | 7% |
| + block when P(only the hand) >= 0.5 | 41% | 96% | 13% |

### Each day separately (app model design)

| model | hand-only flagged (want LOW) | finger while hand moves detected (want high) | still flagged (want low) |
|---|---|---|---|
| day4, trained on older sessions only | 45% | 89% | 17% |
| day5, trained on older sessions only | 52% | 97% | 18% |
| day4, trained on older sessions + the other new day | 37% | 94% | 12% |
| day5, trained on older sessions + the other new day | 59% | 99% | 14% |

## Methods of experiment 09, compared at the same hand-only false rate (mean of day4 and day5)

Thresholds are set on the test windows (to compare methods, not what a live app would get).

### Trained on older sessions only (fresh test of 09)

| method | AUC finger vs hand-only (hand still) | **AUC finger-while-hand-moves vs hand-only** | kept at 20% hand-only false: finger / finger+hand | kept at 10% hand-only false: finger / finger+hand | still flagged (at 20%) |
|---|---|---|---|---|---|
| A. current model, higher confidence required (control) | - | **0.85** | - / 71% | - / 51% | 4% |
| B. slow features added to the first stage | - | **0.86** | - / 75% | - / 44% | 3% |
| C. veto: current score x (1 - 'only the hand is moving', from slow features) | - | **0.82** | - / 68% | - / 25% | 5% |
| D. second opinion: current score x 'finger, not just hand' (fast + slow features, trained on moving windows) | - | **0.84** | - / 69% | - / 43% | 4% |
| E. slow features only as the first stage | - | **0.77** | - / 52% | - / 30% | 14% |

### Trained on older sessions + the other new day

| method | AUC finger vs hand-only (hand still) | **AUC finger-while-hand-moves vs hand-only** | kept at 20% hand-only false: finger / finger+hand | kept at 10% hand-only false: finger / finger+hand | still flagged (at 20%) |
|---|---|---|---|---|---|
| A. current model, higher confidence required (control) | - | **0.90** | - / 84% | - / 64% | 3% |
| B. slow features added to the first stage | - | **0.92** | - / 88% | - / 68% | 3% |
| C. veto: current score x (1 - 'only the hand is moving', from slow features) | - | **0.89** | - / 87% | - / 52% | 5% |
| D. second opinion: current score x 'finger, not just hand' (fast + slow features, trained on moving windows) | - | **0.90** | - / 85% | - / 56% | 3% |
| E. slow features only as the first stage | - | **0.85** | - / 74% | - / 51% | 14% |

## Does adding the hand data change "which finger"? (test: day3, not in training)

| trained on | mean finger F1 | exact finger set | a finger reported when none moved |
|---|---|---|---|
| main + day2 | 0.539 | 54% | 17% |
| main + day2 + day4 + day5 | 0.546 | 54% | 15% |
