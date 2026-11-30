# 07: model changes for "which finger"

Unusable takes left out; windows from 3 s into each test take. Windows with different lengths are different exams (a 1 s window also answers about 0.25 s later). Regenerate: `python experiments/07_model_changes/run.py`.

Rule fixed before running: highest mean finger F1 on the choosing data; the current model stays unless beaten by more than 0.01.

## 1. Choosing (jay main <-> day2, mean of both directions): 57 combinations

Top 10 and the current model. All combinations were compared on the same two sessions, so the top score is optimistic by construction; section 2 is the check.

| combination | mean finger F1 | exact finger set | no finger reported (during finger movement) | a finger reported when none moved | stage 1 bal. acc. |
|---|---|---|---|---|---|
| extra trees, features: current + position-tolerant, rule: at least one finger, 0.5 s window | **0.485** | 35% | 14% | 42% | 0.63 |
| SVM (RBF), features: current, rule: at least one finger, 0.5 s window | **0.484** | 33% | 18% | 40% | 0.60 |
| SVM (RBF), features: current, rule: balanced classes, 0.5 s window | **0.474** | 23% | 42% | 26% | 0.61 |
| extra trees, features: current + position-tolerant, rule: at least one finger, 1 s window | **0.470** | 36% | 4% | 62% | 0.58 |
| extra trees, features: current, rule: at least one finger, 0.5 s window | **0.470** | 36% | 14% | 44% | 0.61 |
| logistic regression, features: current, rule: at least one finger, 0.5 s window | **0.470** | 25% | 16% | 42% | 0.58 |
| gradient boosting, features: current, rule: at least one finger, 0.5 s window | **0.467** | 28% | 17% | 36% | 0.63 |
| SVM (RBF), features: current, rule: at least one finger, 1 s window | **0.465** | 34% | 6% | 53% | 0.61 |
| logistic regression, features: current, rule: balanced classes, 0.5 s window | **0.464** | 15% | 41% | 23% | 0.61 |
| SVM (RBF), features: current, rule: current, 0.5 s window | **0.460** | 23% | 45% | 29% | 0.60 |
| current model (rank 13) | **0.452** | 17% | 51% | 26% | 0.63 |

### One change at a time from the current model (0.5 s)

| change | mean finger F1 | exact finger set | no finger reported (during finger movement) | a finger reported when none moved | stage 1 bal. acc. |
|---|---|---|---|---|---|
| none (current) | **0.452** | 17% | 51% | 26% | 0.63 |
| features: bands only | **0.318** | 13% | 58% | 22% | 0.57 |
| features: position-tolerant | **0.303** | 10% | 51% | 23% | 0.60 |
| features: current + position-tolerant | **0.392** | 15% | 50% | 24% | 0.62 |
| classifier: SVM (RBF) | **0.460** | 23% | 45% | 29% | 0.60 |
| classifier: extra trees | **0.409** | 15% | 71% | 18% | 0.61 |
| classifier: logistic regression | **0.448** | 16% | 43% | 29% | 0.58 |
| rule: at least one finger | **0.467** | 28% | 17% | 36% | 0.63 |
| rule: balanced classes | **0.458** | 18% | 45% | 22% | 0.66 |
| window: 1 s | **0.420** | 16% | 46% | 38% | 0.65 |

**Chosen by the rule: extra trees, features: current + position-tolerant, rule: at least one finger, 0.5 s window.**

## 2. Confirmation on data that played no part in the choice

### jay day3 (trained on main + day2; board moved slightly; each finger alone, so little non-finger data)

| model | mean finger F1 | exact finger set | no finger reported (during finger movement) | a finger reported when none moved | stage 1 bal. acc. |
|---|---|---|---|---|---|
| current model | **0.407** | 25% | 57% | 10% | 0.84 |
| extra trees, features: current + position-tolerant, rule: at least one finger, 0.5 s window | **0.535** | 53% | 8% | 16% | 0.88 |

### gavin, three mounts of the back of the hand, leave one out (mean of 3; beep labels)

| model | mean finger F1 | exact finger set | no finger reported (during finger movement) | a finger reported when none moved | stage 1 bal. acc. |
|---|---|---|---|---|---|
| current model | **0.294** | 22% | 55% | 5% | 0.91 |
| extra trees, features: current + position-tolerant, rule: at least one finger, 0.5 s window | **0.449** | 46% | 9% | 8% | 0.91 |

## 3. Correcting the old labels' timing (train main + day2, test day3, whose timing is right)

| model and training labels | mean finger F1 | exact finger set | no finger reported (during finger movement) | a finger reported when none moved | stage 1 bal. acc. |
|---|---|---|---|---|---|
| current model - labels as recorded | **0.407** | 25% | 57% | 10% | 0.84 |
| current model - labels shifted by each take's camera delay | **0.420** | 29% | 52% | 9% | 0.86 |
| extra trees, features: current + position-tolerant, rule: at least one finger, 0.5 s window - labels as recorded | **0.535** | 53% | 8% | 16% | 0.88 |
| extra trees, features: current + position-tolerant, rule: at least one finger, 0.5 s window - labels shifted by each take's camera delay | **0.523** | 52% | 9% | 15% | 0.88 |
