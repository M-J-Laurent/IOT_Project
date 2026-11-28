# Hand tracker - measured results
_generated 2026-11-01 22:45_

## Target signal (motion recording)

| metric | value |
|---|---|
| sampling rate (measured) | 99.9 Hz (target 100 Hz), jitter 0.06 ms, dropped 0 |
| Nyquist frequency | 50 Hz |
| dominant motion frequency | 0.78 Hz |
| gyro energy below | 90%: 2.7 Hz, 95%: 3.5 Hz, 99%: 10.1 Hz |
| accel energy below | 90%: 2.0 Hz, 95%: 5.9 Hz, 99%: 13.7 Hz |
| oversampling vs 99% band | 4.9x above Nyquist need |
| peak angular rate / accel | 569 deg/s (range +/-500) / 1.60 g (range +/-4) |
| STFT window | 128 samples = 1.28 s Hann, hop 32 = 0.32 s |
| time-frequency resolution | df = 0.78 Hz, dt = 0.32 s (window 1.28 s) |

## Drift (still recording, device untouched)

| metric | value |
|---|---|
| gyro bias (x, y, z) | +0.002, -3.563, +0.659 deg/s |
| gyro noise (std) | 0.437, 0.403, 0.282 deg/s |
| accel noise (std) | 1.0, 1.2, 1.4 mg |
| drift rate after calibration (x, y, z) | -0.14, +2.47, -0.04 deg/min |
| time to 2 / 5 / 10 deg - calibrated | 59.3 s / > 118 s (not reached) / > 118 s (not reached) |
| time to 2 / 5 / 10 deg - NO calibration | 0.6 s / 1.4 s / 2.8 s |
| fused yaw time to 5 deg | > 118 s (not reached) |
| fused roll/pitch max error | 0.28 deg (gravity-corrected, does not grow) |
| position error 1 / 5 / 10 cm (double integration) | 3.0 s / 5.4 s / 7.1 s |

## Latency (hand moves -> sim moves)

| stage | ms | how measured |
|---|---|---|
| wait for next sample (avg) | 5.0 | half the sample period at 100 Hz |
| sensor ODR alignment (avg) | 4.8 | half a 104 Hz IMU output period |
| USB transfer (one-way) | 8.1 | RTT/2 from 200 pings (median RTT 16.2, p95 22.5) |
| sample -> frame drawn (host) | 71.5 (p95 82.8) | live mode, device clock synced to host; includes USB + Python + matplotlib |
| display scan-out (avg) | 8.3 | half a 60 Hz refresh |

**Estimated motion-to-photon latency: ~90 ms** (validate with 240 fps slow-mo video: count frames between hand moving and sim moving).

## Figures
- fig1_raw_signal.png - raw accel/gyro + fused orientation
- fig2_fft_psd.png - FFT + PSD with energy cut-offs
- fig3_stft.png - STFT spectrogram
- fig4_drift.png - orientation + position drift
