# 09 follow-up: a blocker that can only remove detections

Designed after seeing results.md. Cut-off fixed at 0.5 in advance of this run.

## jay main <-> day2, usable takes (mean of both directions)

| flagged as finger movement | hand-only (want LOW) | finger (want high) | finger while hand moves (want high) | gestures | still (want low) |
|---|---|---|---|---|---|
| current model, as it decides now | 28% | 88% | 76% | 82% | 34% |
| + block when P(only the hand) >= 0.5 | 27% | 88% | 75% | 82% | 34% |
| control: current model made stricter, same hand-only rate | 27% | 90% | 77% | 85% | 40% |

Tested on `day2` alone:

| flagged as finger movement | hand-only (want LOW) | finger (want high) | finger while hand moves (want high) | gestures | still (want low) |
|---|---|---|---|---|---|
| current model, as it decides now | 26% | 89% | 96% | 82% | 33% |
| + block when P(only the hand) >= 0.5 | 25% | 89% | 96% | 82% | 33% |
| control: current model made stricter, same hand-only rate | 25% | 92% | 96% | 85% | 44% |

Tested on `main` alone:

| flagged as finger movement | hand-only (want LOW) | finger (want high) | finger while hand moves (want high) | gestures | still (want low) |
|---|---|---|---|---|---|
| current model, as it decides now | 30% | 87% | 55% | - | 34% |
| + block when P(only the hand) >= 0.5 | 29% | 87% | 54% | - | 34% |
| control: current model made stricter, same hand-only rate | 29% | 88% | 59% | - | 36% |

## same, every take

| flagged as finger movement | hand-only (want LOW) | finger (want high) | finger while hand moves (want high) | gestures | still (want low) |
|---|---|---|---|---|---|
| current model, as it decides now | 54% | 86% | 79% | 84% | 34% |
| + block when P(only the hand) >= 0.5 | 53% | 86% | 78% | 84% | 34% |
| control: current model made stricter, same hand-only rate | 53% | 89% | 81% | 92% | 42% |

Tested on `day2` alone:

| flagged as finger movement | hand-only (want LOW) | finger (want high) | finger while hand moves (want high) | gestures | still (want low) |
|---|---|---|---|---|---|
| current model, as it decides now | 72% | 86% | 97% | 84% | 33% |
| + block when P(only the hand) >= 0.5 | 72% | 86% | 97% | 84% | 33% |
| control: current model made stricter, same hand-only rate | 72% | 91% | 98% | 92% | 47% |

Tested on `main` alone:

| flagged as finger movement | hand-only (want LOW) | finger (want high) | finger while hand moves (want high) | gestures | still (want low) |
|---|---|---|---|---|---|
| current model, as it decides now | 36% | 87% | 61% | - | 35% |
| + block when P(only the hand) >= 0.5 | 35% | 87% | 59% | - | 35% |
| control: current model made stricter, same hand-only rate | 35% | 88% | 64% | - | 37% |

## gavin, leave one hand-1 take out (mount already seen)

| flagged as finger movement | hand-only (want LOW) | finger (want high) | finger while hand moves (want high) | gestures | still (want low) |
|---|---|---|---|---|---|
| current model, as it decides now | 43% | - | 95% | - | 15% |
| + block when P(only the hand) >= 0.5 | 43% | - | 95% | - | 15% |
| control: current model made stricter, same hand-only rate | 43% | - | 97% | - | 17% |
