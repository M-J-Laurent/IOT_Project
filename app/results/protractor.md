# Protractor test
_2026-11-29 19:27, 416 Hz, +-4 g, +-1000 deg/s_

| target (deg) | tracker (deg) | error (deg) | accel-only (deg) | time (s) |
|---|---|---|---|---|
| 0 | 0.5 | 0.5 | 0.0 | 4 |
| 45 | 38.0 | 7.0 | 37.4 | 12 |
| 90 | 94.2 | 4.2 | 93.9 | 24 |
| 0 | 12.4 | 12.4 | 0.4 | 29 |

**Worst error: 12.4 deg -> FAIL (goal: under 5 deg)**

The first 0 deg is the reference; the last 0 deg shows how well it comes back (drift).
