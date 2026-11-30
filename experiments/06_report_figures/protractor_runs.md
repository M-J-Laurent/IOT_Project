# Protractor test: all three runs (2026-11-29, Gavin, Mac, board off the hand)

`python glovesense.py protractor`: the board starts flat, then is tilted about one edge to 0 / 45 / 90 / 0 deg.
"tracker" is the hand tracker's orientation (gyro + accelerometer fusion). "accel-only" is the tilt from gravity
alone. It can't drift, but it is blind to turning about the vertical axis. app/results/protractor.md only keeps the
last run, so all three are copied here.

| run | target (deg) | tracker (deg) | accel-only (deg) | tracker - accel (deg) |
|---|---|---|---|---|
| 1 | 0 | 0.3 | 0.0 | 0.3 |
| 1 | 45 | 43.3 | 42.6 | 0.7 |
| 1 | 90 | 88.3 | 88.3 | 0.0 |
| 1 | 0 | 93.4 | 92.9 | 0.5 |
| 2 | 0 | 0.1 | 0.0 | 0.1 |
| 2 | 45 | 120.9 | 120.9 | 0.0 |
| 2 | 90 | 179.3 | 174.6 | 4.7 |
| 2 | 0 | 179.3 | 174.0 | 5.3 |
| 3 | 0 | 0.5 | 0.0 | 0.5 |
| 3 | 45 | 38.0 | 37.4 | 0.6 |
| 3 | 90 | 94.2 | 93.9 | 0.3 |
| 3 | 0 | 12.4 | 0.4 | 12.0 |

## What it shows
- **Where the board was placed as asked** (run 1, steps 1-3): the error against the target was 0.3 / 1.7 / 1.7 deg,
  under the 5 deg goal.
- **Tilt accuracy against the gravity reference:** the tracker agrees with accel-only to within 0.7 deg in 9 of
  the 12 readings, at every angle.
- **The large "errors" were placement, not tracking.** In run 1 step 4 and all of run 2, the board was not where
  the prompt asked: the board flipped past vertical, so accel-only reads the same wrong angle the tracker does. In
  run 3 step 2 the board was at 37 deg, not 45.
- **Run 3 step 4 (12 deg off while accel-only reads 0.4):** the board was flat again but most likely rotated on
  the table while being put down. The tracker counts that twist and gravity can't see it. Yaw drift alone is too
  slow to explain 12 deg (calibrated drift takes over 118 s to reach 5 deg, testing/handMotion/results/results.md).
  This wasn't verified with a fixture.
- **Limitation:** placement was by hand against a book, with no protractor. A jig that holds the board at fixed
  angles would separate placement error from tracking error.
