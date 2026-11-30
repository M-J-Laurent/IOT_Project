# GloveSense: report results
_generated 2026-11-29 19:42 by experiments/03_report_figures/run.py_

Recordings: 200 at 416 Hz (of 200 found in app/finger_data, shared).
| subject | tag (mount / session) | recordings |
|---|---|---|
| gavin | hand-1 | 16 |
| gavin | main | 34 |
| gavin | mount-bare-1 | 16 |
| gavin | mount-bare-2 | 16 |
| gavin | mount-cloth-1 | 16 |
| gavin | mount-flipped-1 | 16 |
| gavin | place-wrist-1 | 16 |
| jay | main | 70 |

Parts A-D and F use the normal-mount sessions only (main: 104 recordings), because part E shows that models do not carry over between mounts. Part E uses every mount session.

## A. Finger signal spectrum (Lab 9: FFT of the target signal)
![A_finger_psd.png](figs/A_finger_psd.png)

Extra energy while a finger moves (moving minus still) and how much of it lies above each cut-off. Energy above a cut-off is lost if the sensor runs at twice that cut-off.
| sensor | peak of the extra energy | share above 26 Hz (lost at 52 Hz) | share above 52 Hz (lost at 104 Hz) | share above 104 Hz (lost at 208 Hz) | median move/still power ratio |
|---|---|---|---|---|---|
| accelerometer | 1.7 Hz | 0.150 | 0.036 | 0.006 | 16.137 |
| gyroscope | 1.7 Hz | 0.016 | 0.003 | 0.000 | 4.750 |

## B. Key features and t-SNE (Lab 9: key features, feature extraction, visualise + effectiveness)
Feature extraction: 0.5 s windows every 0.1 s. Per window: log band power in 8 log-spaced bands (2 Hz to 0.45 x sample rate) for each accel/gyro axis and the accel/gyro sums (64), plus 24 signed features (mean, net change, std per axis, axis-pair correlations) after removing the take's own still baseline. Every feature is normalised by the median of that take's still windows (a per-wear calibration).

| rank | feature | ANOVA F (which finger) |
|---|---|---|
| 1 | corr_gYZ | 379.090 |
| 2 | std_gZ | 272.179 |
| 3 | std_aX | 250.763 |
| 4 | corr_gXY | 210.958 |
| 5 | std_aY | 143.936 |
| 6 | gX_b7 | 122.928 |
| 7 | std_gY | 105.434 |
| 8 | corr_aXY | 102.538 |
| 9 | std_aZ | 101.942 |
| 10 | aX_b3 | 101.777 |
| 11 | gyr_b7 | 99.874 |
| 12 | corr_gXZ | 99.390 |

![B_top_features.png](figs/B_top_features.png)

Silhouette of the 5 finger classes in feature space (-1..1, higher = fingers form tighter, separate groups):
| feature set | silhouette |
|---|---|
| band | -0.078 |
| signed | -0.090 |
| both | -0.084 |

![B_tsne_fingers.png](figs/B_tsne_fingers.png)

## C. Classifiers on these features (Lab 10: SVM + validation; group: compare with baselines)
Windows: 15192 total, 8826 with a finger moving, 6827 with exactly one finger moving. Folds grouped by recording (104 recordings).

| method | F1: did a finger move? | macro F1: which finger? |
|---|---|---|
| Energy detector, no learning (lab06) | 0.762 | n/a |
| SVM (RBF) | 0.781 | 0.556 |
| SVM (linear) | 0.773 | 0.472 |
| Gradient boosting (app) | 0.797 | 0.545 |
| Logistic regression | 0.773 | 0.464 |
| Majority class (floor) | 0.735 | 0.084 |

Per finger (F1, 'which finger' task):
| method | thumb | index | middle | ring | pinky |
|---|---|---|---|---|---|
| SVM (RBF) | 0.494 | 0.741 | 0.492 | 0.443 | 0.611 |
| Gradient boosting (app) | 0.488 | 0.771 | 0.516 | 0.436 | 0.514 |

![C_classifiers.png](figs/C_classifiers.png)

![C_svm_confusion.png](figs/C_svm_confusion.png)

## D. Why these settings (one change at a time, everything else at the app's settings)
| choice | setting | SVM: finger moved F1 | SVM: which finger F1 | GB: finger moved F1 | GB: which finger F1 |
|---|---|---|---|---|---|
| sample rate | 416 Hz (used) | 0.781 | 0.556 | 0.797 | 0.545 |
| sample rate | 208 Hz | 0.777 | 0.549 | 0.801 | 0.522 |
| sample rate | 104 Hz | 0.774 | 0.497 | 0.798 | 0.512 |
| window | 0.25 s | 0.694 | 0.571 | 0.707 | 0.567 |
| window | 0.5 s (used) | 0.781 | 0.556 | 0.797 | 0.545 |
| window | 1.0 s | 0.848 | 0.604 | 0.872 | 0.553 |
| features | band power only | 0.785 | 0.465 | 0.799 | 0.421 |
| features | signed only | 0.755 | 0.487 | 0.783 | 0.509 |
| features | both (used) | 0.781 | 0.556 | 0.797 | 0.545 |

![D_why_settings.png](figs/D_why_settings.png)

## E. Mounting (train on one mount, test on another)
**SVM (RBF)**, macro F1 'which finger' (rows = trained on, columns = tested on; diagonal = cross-validated within that group):
| trained on \ tested on | main | mount-bare-1 | mount-bare-2 | mount-cloth-1 | mount-flipped-1 | place-wrist-1 |
|---|---|---|---|---|---|---|
| main | 0.489 | 0.175 | 0.190 | 0.078 | 0.189 | 0.145 |
| mount-bare-1 | 0.137 | 0.397 | 0.379 | 0.385 | 0.131 | 0.143 |
| mount-bare-2 | 0.290 | 0.406 | 0.261 | 0.357 | 0.102 | 0.217 |
| mount-cloth-1 | 0.224 | 0.362 | 0.261 | 0.286 | 0.304 | 0.197 |
| mount-flipped-1 | 0.227 | 0.132 | 0.138 | 0.094 | 0.310 | 0.199 |
| place-wrist-1 | 0.094 | 0.152 | 0.090 | 0.273 | 0.145 | 0.243 |

**Gradient boosting (app)**, macro F1 'which finger' (rows = trained on, columns = tested on; diagonal = cross-validated within that group):
| trained on \ tested on | main | mount-bare-1 | mount-bare-2 | mount-cloth-1 | mount-flipped-1 | place-wrist-1 |
|---|---|---|---|---|---|---|
| main | 0.470 | 0.147 | 0.158 | 0.173 | 0.253 | 0.161 |
| mount-bare-1 | 0.148 | 0.313 | 0.251 | 0.389 | 0.128 | 0.265 |
| mount-bare-2 | 0.151 | 0.485 | 0.208 | 0.415 | 0.138 | 0.170 |
| mount-cloth-1 | 0.155 | 0.348 | 0.382 | 0.245 | 0.204 | 0.172 |
| mount-flipped-1 | 0.316 | 0.086 | 0.126 | 0.103 | 0.211 | 0.180 |
| place-wrist-1 | 0.154 | 0.267 | 0.104 | 0.237 | 0.101 | 0.273 |

![E_mounts_gavin.png](figs/E_mounts_gavin.png)

## F. People (train on one team member, test on the other)
**SVM (RBF)**, macro F1 'which finger' (rows = trained on, columns = tested on; diagonal = cross-validated within that group):
| trained on \ tested on | gavin | jay |
|---|---|---|
| gavin | 0.489 | 0.173 |
| jay | 0.255 | 0.572 |

**Gradient boosting (app)**, macro F1 'which finger' (rows = trained on, columns = tested on; diagonal = cross-validated within that group):
| trained on \ tested on | gavin | jay |
|---|---|---|
| gavin | 0.470 | 0.238 |
| jay | 0.192 | 0.584 |

![F_people.png](figs/F_people.png)

## H. Hand-motion type (Lab 9 + 10 on the hand signal)
Main result: gavin, session(s) hand-1 (16 recordings, one person, one mount). Pooled data is compared at the end.

2.0 s windows every 0.5 s. Windows per class: still 112, wrist-flex 60, wrist-rotate 60, arm-swing 60, translate 60, walk 60.
Feature design from the spectrum: hand motion is slow (dominant ~0.8 Hz, 95% of gyro energy under 3.5 Hz), so the window is 2 s (0.5 Hz resolution) and the bands are 0.3-1-2-4-8-16 Hz, plus time-domain mean/std/range per axis and of |a|, |g| (the mean of the accelerometer = which way the hand points relative to gravity).

![H_hand_psd.png](figs/H_hand_psd.png)

| rank | feature | ANOVA F |
|---|---|---|
| 1 | aZ_std | 660.605 |
| 2 | gY_std | 639.641 |
| 3 | gY_mean | 517.617 |
| 4 | |g|_mean | 499.625 |
| 5 | |a|_range | 425.421 |
| 6 | gX_range | 415.982 |
| 7 | aY_mean | 409.329 |
| 8 | gX_std | 389.771 |
| 9 | |g|_2-4Hz | 341.996 |
| 10 | |g|_8-16Hz | 293.589 |

Macro F1 over the motion types, folds grouped by recording (feature-set comparison with the SVM):
| method | time-domain only | frequency only (0.3-16 Hz) | orientation-free (|a|, |g| only) | both (designed) | finger features (2 Hz+) instead |
|---|---|---|---|---|---|
| SVM (RBF) | 0.708 | 0.615 | 0.693 | 0.678 | 0.351 |
| SVM (linear) |  |  |  | 0.817 |  |
| Gradient boosting (app) |  |  |  | 0.669 |  |
| Logistic regression |  |  |  | 0.710 |  |
| Majority class (floor) |  |  |  | 0.032 |  |

![H_svm_confusion.png](figs/H_svm_confusion.png)

![H_hand_tsne.png](figs/H_hand_tsne.png)

Does one model work across people and mounts? (SVM, designed features, folds grouped by recording)
| data | windows | macro F1 |
|---|---|---|
| gavin, hand-1 (main result) | 412 | 0.678 |
| gavin, all sessions/mounts pooled | 2652 | 0.542 |
| jay only | 2092 | 0.306 |
| everyone pooled | 4744 | 0.302 |

_took 355 s_
