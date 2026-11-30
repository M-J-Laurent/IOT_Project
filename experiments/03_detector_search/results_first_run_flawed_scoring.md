# 03: choosing the event-detector settings

Data: jay, sessions `main` (70 takes) and `day2` (82 takes) (board re-mounted in between). Goal: highest finger recall with false alarms <= 5%. 300 trials per search, 3 seeds. Regenerate: `python experiments/03_detector_search/run.py`.

## Searched on one session, scored on the other

Mean over both directions (and over seeds for the searches; ± is the standard deviation over seeds of that mean).

| method | search-session recall / false alarm | **held-out recall** | **held-out false alarm** | held-out recall range | held-out firing, hand-only |
|---|---|---|---|---|---|
| lab06-style default (2-20 Hz, 8x) | 0.876 / 0.084 | **0.876** | **0.084** | 0.83 - 0.92 | 0.93 |
| old grid winner (4-45 Hz, 16x) | 0.832 / 0.030 | **0.832** | **0.030** | 0.79 - 0.87 | 0.73 |
| random search | 0.902 / 0.042 | **0.883** ± 0.016 | **0.044** | 0.84 - 0.94 | 0.66 |
| Bayesian search (TPE) | 0.918 / 0.049 | **0.918** ± 0.010 | **0.058** | 0.90 - 0.94 | 0.72 |

The fixed settings were not tuned to the 5% limit, so compare their recall together with their false alarm. The old grid winner was picked on `main` (with an earlier scoring), so only its `day2` score is truly held-out.

## How fast each search improves

Best objective found so far on the search session (recall, minus 20 x any false alarm above the limit), mean over both sessions and all seeds:

| sampler | 25 trials | 50 trials | 100 trials | 150 trials | 200 trials | 300 trials |
|---|---|---|---|---|---|---|
| random | 0.865 | 0.884 | 0.886 | 0.898 | 0.899 | 0.901 |
| tpe | 0.865 | 0.892 | 0.909 | 0.913 | 0.916 | 0.918 |

## Searched on both sessions together (no held-out data left for these)

One search per seed. If very different settings score about the same, the exact values are not meaningful.

| seed | recall | false alarm | settings |
|---|---|---|---|
| 0 | 0.908 | 0.041 | acc 58.68-190 Hz, gyro 19.55-43.88 Hz, fuse gyr, start 6.63x / stop 2.34x, on 11 ms, off 25 ms, smoothing 21 ms |
| 1 | 0.907 | 0.049 | acc 1-19.47 Hz, gyro 18.1-190 Hz, fuse gyr, start 7.53x / stop 5.76x, on 32 ms, off 288 ms, smoothing 18 ms |
| 2 | 0.924 | 0.050 | acc 24.87-190 Hz, gyro 0.4-2.22 Hz, fuse acc, start 6x / stop 5.63x, on 9 ms, off 33 ms, smoothing 10 ms |

### Best of these: all groups of takes, both sessions

acc 24.87-190 Hz, gyro 0.4-2.22 Hz, fuse acc, start 6x / stop 5.63x, on 9 ms, off 33 ms, smoothing 10 ms

```
                                   |     finger takes, hand still     | fingers+hand  |flagged, no finger truth 
                                   | recall falseAl false/min   onset | recall falseAl|  hand-only    gesture
best searched                      |   0.92   0.050      40.8   -14ms |   0.89    0.19|       0.55       0.63
lab06-style default                |   0.88   0.084       7.8   +94ms |   0.86    0.28|       0.93       0.78
old grid winner                    |   0.83   0.030       3.8   +88ms |   0.72    0.18|       0.73       0.69
```
