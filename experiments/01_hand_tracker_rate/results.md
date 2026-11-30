# Experiment 01: sample stream for the hand tracker

_2026-11-29; data: jay/main, sensor ~432 Hz. 'filtered' = 4th-order Butterworth low-pass at 43 Hz (group delay 9.3 ms), then every 4th sample (108 Hz)._

## Finger-only takes (n=54): the hand is meant to be still

| metric (median over takes) | full | filtered | naive | better |
|---|---|---|---|---|
| tracker says 'at rest' (% of time) | 56.45 | 57.69 | 57.90 | higher |
| max orientation excursion from start (deg) | 9.16 | 9.28 | 9.24 | lower |
| orientation change start -> end (deg) | 4.23 | 4.33 | 4.28 | lower |
| max position excursion (cm) | 4.57 | 4.54 | 4.98 | lower |
| table mode: time judged 'moving' (%) | 93.87 | 93.10 | 93.54 | lower |
| table mode: false moves per take | 3.00 | 3.00 | 3.00 | lower |
| tracker CPU (% of one core) | 0.99 | 0.24 | 0.25 | lower |
| takes where calibration finished | 54/54 | 54/54 | 54/54 | higher |

Mean over takes (shows the outliers the median hides):

| metric | full | filtered | naive |
|---|---|---|---|
| tracker says 'at rest' (% of time) | 55.66 | 57.11 | 56.97 |
| max orientation excursion from start (deg) | 11.01 | 11.01 | 11.06 |
| orientation change start -> end (deg) | 6.52 | 6.50 | 6.52 |
| max position excursion (cm) | 13.41 | 12.69 | 12.79 |
| table mode: time judged 'moving' (%) | 91.66 | 90.93 | 91.36 |
| table mode: false moves per take | 3.78 | 4.54 | 4.44 |

## Takes with real hand motion (n=15): how much do the variants disagree with 'full'?

No external reference, so this only shows whether downsampling changes the answer.

| variant | orientation difference, median (deg) | 95th percentile (deg) |
|---|---|---|
| filtered | 0.38 | 1.53 |
| naive | 0.25 | 1.11 |
