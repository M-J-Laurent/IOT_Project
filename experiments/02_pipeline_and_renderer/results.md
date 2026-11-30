# Experiment 02: pipeline compute budget and renderer

_2026-11-29; Windows AMD64; replay of `jay_index_p50-0-50_x10_slow_hand-none_gest-none_20261124-012719.csv` with the trained finger model, 20 s per renderer. Same pipeline (app/pipeline.py), only the renderer differs._

## Cost of one finger-model update

| step | ms (median) |
|---|---|
| features for one 0.5 s window | 0.31 |
| 11 tree models, scikit-learn default threading | 12.6 |
| 11 tree models, 1 OpenMP thread (used by the app) | 9.5 |

## Renderer comparison (whole app)

| measure | OpenGL (gl) | matplotlib (mpl) |
|---|---|---|
| frames per second | 66.5 | 6.6 |
| sensor sample -> frame drawn, median ms | 7.2 | 151.3 |
| sensor sample -> frame drawn, 95th pct ms | 11.8 | 164.7 |
| samples received per second | 432 | 432 |
| samples lost | 0 | 0 |
| hand tracker lag, 95th pct ms | 0.34 | 0.96 |
| model run time in the app, median ms | 6.3 | 8.8 |
| time between model runs, median / 95th pct ms (target 100) | 101 / 107 | 101 / 108 |
| model updates skipped | 0 | 0 |
| longest gap in the serial reader loop, ms | 15 | 17 |

Latency here ends when the frame is submitted to be drawn; screen refresh adds on average ~8 ms (60 Hz). The GPU may still be working when the OpenGL timestamp is taken, so a 240 fps slow-motion video is the way to verify it.
