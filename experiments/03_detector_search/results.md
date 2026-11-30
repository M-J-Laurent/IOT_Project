# 03: choosing the event-detector settings

Data: jay, sessions `main` (70 takes) and `day2` (82 takes) (board re-mounted in between). Goal: highest finger recall with false alarms <= 5% and false triggers <= 10/min. 300 trials per search, 3 seeds. Regenerate: `python experiments/03_detector_search/run.py`.

## Searched on one session, scored on the other

Mean over both directions (and over seeds for the searches; ± is the standard deviation over seeds of that mean).

| method | search-session recall / false alarm | **held-out recall** | **held-out false alarm** | held-out recall range | held-out false triggers/min | held-out firing, hand-only |
|---|---|---|---|---|---|---|
| lab06-style default (2-20 Hz, 8x) | 0.772 / 0.084 | **0.772** | **0.084** | 0.71 - 0.84 | 7.8 | 0.93 |
| old grid winner (4-45 Hz, 16x) | 0.703 / 0.030 | **0.703** | **0.030** | 0.65 - 0.76 | 3.7 | 0.73 |
| random search | 0.800 / 0.047 | **0.800** ± 0.004 | **0.049** | 0.78 - 0.82 | 4.6 | 0.72 |
| Bayesian search (TPE) | 0.805 / 0.049 | **0.802** ± 0.020 | **0.060** | 0.74 - 0.84 | 5.9 | 0.75 |

The fixed settings were not tuned to these limits, so compare their recall together with their false alarm. The old grid winner was picked on `main` (with an earlier scoring), so only its `day2` score is truly held-out.

## How fast each search improves

Best objective found so far on the search session (recall, minus penalties for breaking either limit), mean over both sessions and all seeds:

| sampler | 25 trials | 50 trials | 100 trials | 150 trials | 200 trials | 300 trials |
|---|---|---|---|---|---|---|
| random | 0.735 | 0.758 | 0.775 | 0.786 | 0.786 | 0.795 |
| tpe | 0.735 | 0.765 | 0.782 | 0.797 | 0.800 | 0.805 |

## Searched on both sessions together (no held-out data left for these)

One search per seed. If very different settings score about the same, the exact values are not meaningful.

| seed | recall | false alarm | false/min | settings |
|---|---|---|---|---|
| 0 | 0.800 | 0.049 | 6.6 | acc 18.01-190 Hz, gyro 1.8-4.41 Hz, fuse acc, start 9.57x / stop 2.84x, on 6 ms, off 28 ms, smoothing 70 ms |
| 1 | 0.807 | 0.050 | 4.4 | acc 4.2-72.45 Hz, gyro 19.71-190 Hz, fuse gyr, start 12.9x / stop 8.39x, on 16 ms, off 393 ms, smoothing 18 ms |
| 2 | 0.809 | 0.048 | 6.3 | acc 0.57-1.18 Hz, gyro 17.96-56.39 Hz, fuse gyr, start 6.83x / stop 6.22x, on 8 ms, off 226 ms, smoothing 47 ms |

### Best of these: all groups of takes, both sessions

acc 0.57-1.18 Hz, gyro 17.96-56.39 Hz, fuse gyr, start 6.83x / stop 6.22x, on 8 ms, off 226 ms, smoothing 47 ms

```
                                   |     finger takes, hand still     | fingers+hand  |flagged, no finger truth 
                                   | recall falseAl false/min   onset | recall falseAl|  hand-only    gesture
best searched                      |   0.81   0.048       6.3   +27ms |   0.80    0.27|       0.76       0.80
lab06-style default                |   0.77   0.084       7.8   +94ms |   0.79    0.28|       0.93       0.78
old grid winner                    |   0.70   0.030       3.8   +88ms |   0.64    0.18|       0.73       0.69
```

## History

The first run ([results_first_run_flawed_scoring.md](results_first_run_flawed_scoring.md)) counted recall after padding each detection by +-0.15 s but false alarm without padding. Bayesian search found that a detector flickering in short pulses scored high this way (about 41 false triggers/min vs 4-8 for the fixed settings). Fixed by scoring both on the unpadded output and limiting false triggers per minute. Recall numbers in the two files are therefore not comparable.
