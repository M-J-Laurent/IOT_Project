# 06: wrong fingers in the live test - app problem or mounting problem?

15 usable takes in `day3` (each finger alone, 3 paths, medium speed, 5 reps). Windows from 3 s into each take. Saved model: trained 2026-11-29 20:11 on 133 takes of main + day2 (which have the old recorder timing). C and D have each seen only 2 other takes of the tested finger. Regenerate: `app\.venv\Scripts\python experiments\06_new_mounting\run.py`.

## A. Saved app model (main + day2), offline features

Finger windows detected as 'finger': **93%**. Still windows left still: **68%**. Exact finger set on finger windows: **27%**. Mean finger F1: **0.40** (thumb 0.35, index 0.19, middle 0.49, ring 0.60, pinky 0.40).

Takes of ONE finger: share of its movement windows in which each finger was reported (diagonal = correct).

| moved \ reported | thumb | index | middle | ring | pinky | nothing |
|---|---|---|---|---|---|---|
| thumb | **25%** | 10% | 0% | 3% | 6% | 63% |
| index | 4% | **13%** | 6% | 2% | 15% | 68% |
| middle | 12% | 9% | **35%** | 16% | 11% | 46% |
| ring | 1% | 1% | 2% | **58%** | 0% | 41% |
| pinky | 2% | 2% | 1% | 8% | **33%** | 57% |

## B. Saved app model, through the live predictor

Finger windows detected as 'finger': **93%**. Still windows left still: **69%**. Exact finger set on finger windows: **26%**. Mean finger F1: **0.40** (thumb 0.39, index 0.19, middle 0.50, ring 0.54, pinky 0.38).

Takes of ONE finger: share of its movement windows in which each finger was reported (diagonal = correct).

| moved \ reported | thumb | index | middle | ring | pinky | nothing |
|---|---|---|---|---|---|---|
| thumb | **31%** | 7% | 0% | 4% | 6% | 61% |
| index | 8% | **13%** | 5% | 3% | 14% | 65% |
| middle | 12% | 8% | **36%** | 17% | 11% | 44% |
| ring | 1% | 2% | 2% | **53%** | 0% | 46% |
| pinky | 1% | 2% | 1% | 11% | **31%** | 56% |

## C. Trained only on the OTHER day3 takes (same mounting)

Finger windows detected as 'finger': **94%**. Still windows left still: **64%**. Exact finger set on finger windows: **18%**. Mean finger F1: **0.26** (thumb 0.41, index 0.18, middle 0.13, ring 0.32, pinky 0.27).

Takes of ONE finger: share of its movement windows in which each finger was reported (diagonal = correct).

| moved \ reported | thumb | index | middle | ring | pinky | nothing |
|---|---|---|---|---|---|---|
| thumb | **28%** | 9% | 3% | 2% | 2% | 59% |
| index | 5% | **15%** | 7% | 0% | 8% | 66% |
| middle | 0% | 26% | **8%** | 18% | 6% | 46% |
| ring | 1% | 0% | 2% | **26%** | 8% | 63% |
| pinky | 1% | 11% | 0% | 6% | **20%** | 65% |

## D. main + day2 + the other day3 takes

Finger windows detected as 'finger': **93%**. Still windows left still: **72%**. Exact finger set on finger windows: **25%**. Mean finger F1: **0.39** (thumb 0.44, index 0.29, middle 0.44, ring 0.41, pinky 0.39).

Takes of ONE finger: share of its movement windows in which each finger was reported (diagonal = correct).

| moved \ reported | thumb | index | middle | ring | pinky | nothing |
|---|---|---|---|---|---|---|
| thumb | **32%** | 8% | 0% | 3% | 2% | 62% |
| index | 2% | **20%** | 9% | 0% | 13% | 62% |
| middle | 9% | 5% | **32%** | 26% | 5% | 45% |
| ring | 0% | 0% | 2% | **38%** | 0% | 60% |
| pinky | 1% | 3% | 1% | 10% | **29%** | 59% |
