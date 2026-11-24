# Processing & model plan

## 1. Frequency analysis (first thing to do with the data)
1. Record `single` at `--rate 833` once (and `--rate 416` for the rest). `python view.py <csv> --psd` overlays REST vs MOVE spectra.
2. Per finger/direction/speed compute the spectrogram + mean PSD ratio MOVE/REST. Questions to answer:
   - Where does finger energy sit? (lab06 assumed 2–20 Hz; tendon/muscle vibration may extend to 50–150 Hz, and fast curls have lower-frequency motion content.)
   - Is it accel- or gyro-dominated, and which axes? (mount-dependent; pick channels per user later.)
   - Does speed change the band (slow vs fast)? If so use a filter *bank* instead of one band-pass.
3. Pick ODR = ~2.5× the top useful frequency, set the sensor's anti-alias bandwidth accordingly (firmware already scales it), keep gyro and accel at the same ODR.
4. Keep lab06's causal chain (bias removal from the REST segment → 3-sample median → Butterworth band-pass → EMA energy → hysteresis thresholds scaled from still noise). It already carries over to real time and to C#. Use the REST phase of every recording (and the calibration step) to set per-user noise floors.
5. Gravity: accel includes orientation, so hand rotation looks like signal. High-pass (~0.5–1 Hz) before everything and use gyro/orientation-invariant features (norms, per-axis energies) – the `hand` set exists to measure how much this matters.

## 2. Event detection
Run the lab06 detector on both accel and gyro, then fuse (OR, or weighted sum of normalised energies). Score it with the labels we have:
nominal position changes ⇒ true events (± ~250 ms tolerance), REST/END/hand-only/gesture sets ⇒ must not fire (for finger events).
Tune `HI/LO/ON_N/OFF_N/ALPHA` for event recall vs false alarms/latency. The `cue` column gives expected event times per rep.

## 3. Models – recommendations
Your 3-stage idea is sound; my suggested adjustments:

**Stage 0 – energy gate (no ML).** The detector above. Cheap, always on, produces a window around each event (e.g. −100 ms … +400 ms) so models only run on events.

**Stage 1 – "finger event vs everything else"** (your classifier). Keep it, but make the "else" classes explicit labels: *still, hand-only motion, finger+hand, gesture (snap/clap), too small*. Open-set rejection matters more than accuracy here since VR users do random things; use a confidence threshold / "unknown" output.

**Stage 2 – which finger(s)**: **multi-label** (5 sigmoids), not single-class, because combos are in the data set. Add **direction** (curl vs open) as a head here – flexion and extension excite the tendons differently and it is essential for stage 3.

**Stage 3 – how much**: do *not* regress absolute position from the vibration window. Vibration appears while a finger **moves**; a held finger is nearly silent, so absolute pose is not observable from a single window. Regress the **signed displacement** Δ per event per active finger and keep a state:
`pos_f ← clip(pos_f + Δ_f, 0, 1)`, starting at 0.5 after the calibration pose. Your instinct to feed the previous position is right – feed `pos_f` in as an input, since from `pos=0` a curl is impossible and the allowed Δ is `[−pos, 1−pos]` (use it to clamp/mask). Expect drift: re-anchor whenever stage 2/3 sees a "return to rest" pattern, on long still periods with the hand relaxed (decay slowly toward 0.5), and optionally via a prompted re-calibration pose.

**Implementation path (in this order, each is a baseline for the next):**
1. *Features + classical ML*: per-window band energies (filter bank) per axis, RMS, zero-crossings, spectral centroid, inter-axis correlation → logistic regression / gradient-boosted trees (stages 1–2) and ridge/GBM (stage 3). Small data, interpretable, shows quickly which features matter.
2. *Small 1D-CNN/TCN* (depthwise-separable, ~10–50k params) on 6×N windows (or log-spectrogram) with multi-task heads (stage 1 + finger multi-label + direction + Δ). One shared backbone with separate heads trains better with this little data than three independent nets; at inference you can still cascade (gate by stage 1, mask by stage 2).
3. Augmentation: random gain, time-stretch (speed), small time shifts, axis-wise noise, mixing a hand-motion recording into a finger recording (the `hand` set provides the real thing to validate against).
4. Export to ONNX → Unity (Inference Engine, formerly Sentis) or implement the classical pipeline directly in C#. Keep window sizes/filters in one shared config so Python and C# match; verify with golden test vectors from the recordings.

**Evaluation – avoid the usual trap:** split by *tag/session and subject*, never random windows (neighbouring windows are near-duplicates). Report leave-one-session-out and leave-one-subject-out results; the gap between them quantifies how much calibration is needed.

## 4. Per-user calibration
Collected with `record.py session calib` (each finger curl/open ×3 at medium speed, ~2 min) – the same format as training data, so no extra code path.
Recommended adaptation tiers, cheapest first:
1. **Signal normalisation**: per-user per-channel noise floor and gain from the rest baseline and calibration reps (a few numbers; works for any model).
2. **Head-only adaptation**: freeze the backbone, refit the final layers (or a prototype/nearest-class-mean classifier on the embeddings) on the calibration events. A few dozen labelled reps is enough for this.
3. **Output calibration for stage 3**: calibration gives known extremes (0 and 1 from rest), so fit a per-finger gain on Δ (and maybe an isotonic map) so that the integrated position reaches 0/1 at the extremes.
4. If still weak: add a per-user FiLM/affine layer on the embedding trained on calibration data only.
Also useful: ask for a short "re-seat" calibration whenever the board is remounted – mounting variation is probably larger than person variation.

## 5. Risks / things worth deciding early
- **Labels are nominal** (metronome). For the regression stage the real continuous positions would be much better: record a webcam with MediaPipe Hands (finger curl angles) at the same time, sync with a clap/tap visible in both video and IMU, and use it as ground truth for training only. Worth doing before investing in stage 3.
- **Mounting** (wrist, back of hand, controller body?) changes everything; decide the form factor before collecting large data, or record each mount as its own `--tag`.
- **How many subjects**: user-specific calibration helps, but a few (5+) subjects with several sessions each is what makes the base model transfer.
- Snap/clap: use the PDM microphone (onboard on the Sense) – an acoustic onset is far more reliable than the IMU; the IMU just corroborates.
- Latency budget for VR: bandpass + EMA + `ON_N` samples ≈ 50–100 ms before stage 1 fires. Measure it with the cue timestamps.
