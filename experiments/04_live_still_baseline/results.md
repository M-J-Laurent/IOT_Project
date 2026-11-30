# 04: the live predictor's still reference

All 416/s takes of jay `main` and `day2`; windows from 3 s into each take onward. `agrees with offline` = the live feature path gives the same decision as the offline pipeline. The other columns score against the camera labels: stage 1 balanced accuracy (still / finger / other), mean per-finger F1, and exact finger set on finger windows. Regenerate: `app\.venv\Scripts\python experiments\04_live_still_baseline\run.py`.

## trained on main, tested on day2 (11041 windows)

| still reference | agrees with offline: stage 1 | agrees: finger set | stage 1 bal. acc. | mean finger F1 | exact set |
|---|---|---|---|---|---|
| live, old: from the first sample, 2 s | 88.9% | 66.5% | 0.542 | 0.432 | 0.182 |
| live, skip 0.5 s, then 1.5 s | 90.7% | 71.7% | 0.535 | 0.447 | 0.190 |
| live, skip 1 s, then 1.5 s | 98.2% | 94.8% | 0.534 | 0.478 | 0.219 |
| offline's reference (cannot be done live) | 100.0% | 100.0% | 0.532 | 0.479 | 0.225 |
| *offline pipeline itself* | | | 0.532 | 0.479 | 0.225 |

## trained on day2, tested on main (9448 windows)

| still reference | agrees with offline: stage 1 | agrees: finger set | stage 1 bal. acc. | mean finger F1 | exact set |
|---|---|---|---|---|---|
| live, old: from the first sample, 2 s | 91.9% | 81.9% | 0.669 | 0.428 | 0.138 |
| live, skip 0.5 s, then 1.5 s | 93.2% | 84.6% | 0.683 | 0.445 | 0.147 |
| live, skip 1 s, then 1.5 s | 99.0% | 97.5% | 0.672 | 0.460 | 0.162 |
| offline's reference (cannot be done live) | 100.0% | 100.0% | 0.674 | 0.459 | 0.162 |
| *offline pipeline itself* | | | 0.674 | 0.459 | 0.162 |

## published model (trained on main), tested on day2 (11041 windows)

| still reference | agrees with offline: stage 1 | agrees: finger set | stage 1 bal. acc. | mean finger F1 | exact set |
|---|---|---|---|---|---|
| live, old: from the first sample, 2 s | 88.9% | 66.5% | 0.542 | 0.432 | 0.182 |
| live, skip 0.5 s, then 1.5 s | 90.7% | 71.7% | 0.535 | 0.447 | 0.190 |
| live, skip 1 s, then 1.5 s | 98.2% | 94.8% | 0.534 | 0.478 | 0.219 |
| offline's reference (cannot be done live) | 100.0% | 100.0% | 0.532 | 0.479 | 0.225 |
| *offline pipeline itself* | | | 0.532 | 0.479 | 0.225 |

## published model (trained on main), tested on main (its training data) (9448 windows)

| still reference | agrees with offline: stage 1 | agrees: finger set | stage 1 bal. acc. | mean finger F1 | exact set |
|---|---|---|---|---|---|
| live, old: from the first sample, 2 s | 93.2% | 81.2% | 0.873 | 0.823 | 0.642 |
| live, skip 0.5 s, then 1.5 s | 94.7% | 86.2% | 0.889 | 0.857 | 0.690 |
| live, skip 1 s, then 1.5 s | 99.2% | 97.6% | 0.925 | 0.903 | 0.785 |
| offline's reference (cannot be done live) | 100.0% | 100.0% | 0.929 | 0.910 | 0.801 |
| *offline pipeline itself* | | | 0.929 | 0.910 | 0.801 |

## How still is the first second?

Spread of the signal in 0-1 s and 1-3 s of each take (median over takes of the summed per-axis standard deviation):

| session | accel 0-1 s (g) | accel 1-3 s | gyro 0-1 s (deg/s) | gyro 1-3 s |
|---|---|---|---|---|
| main | 0.0248 | 0.0193 | 3.04 | 2.10 |
| day2 | 0.0843 | 0.0594 | 12.32 | 7.98 |
