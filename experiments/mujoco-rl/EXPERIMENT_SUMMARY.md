# Master locomotion experiment summary

Updated 2026-12-07 02:26 UTC.

The current comparison trains seven fresh policies on the 3.9 kg hardware model, with no domain randomization and 15 million requested transitions per policy. Each uses the phase-aware actor, forward tracking, lateral/yaw penalties, and explicit stance/swing contact reward. PPO rounds the budget to full batches.

Each native MuJoCo test starts from the fixed settled pose and requests 20 seconds. The averages include startup and all samples until completion or a fall. Forward and lateral velocity are whole-robot COM velocities in the nose frame (m/s); yaw is signed yaw rate (rad/s), with zero commanded yaw. Yaw RMS is also shown because a signed average can hide oscillation. Contact is force magnitude >1 N at the end of each 20 ms control interval.

Foot order: **1 rear right, 2 front right, 3 front left, 4 rear left**. Contact percentages are fractions of all observed samples, not desired stance fractions. The switching test uses equal segments: stop, +0.15, stop, −0.15, stop m/s. Its row reports the average over that entire sequence.

## Current experiment status

| Policy | Actions | State | Saved transitions | Native tests survived |
| --- | ---: | --- | ---: | ---: |
| trot-4 | 4 | complete | 15,052,800 | 8/8 |
| bound-4 | 4 | complete | 15,052,800 | 8/8 |
| pace-4 | 4 | complete | 15,052,800 | 8/8 |
| walk-4 | 4 | complete | 15,052,800 | 8/8 |
| trot-2 | 2 | complete | 15,052,800 | 8/8 |
| bound-2 | 2 | complete | 15,052,800 | 8/8 |
| pace-2 | 2 | complete | 15,052,800 | 8/8 |

Suite records: [suite.json](runs/gaits-20261206/suite.json). Results below appear only after native evaluation completes.

Launch source commit: `0d5af3bb5ad5f360a31d65696f0479fe21d55259`. The source hashes in suite.json identify the exact files used for training.

Checkpoint, configuration, numerical, and provenance checks: [validation.json](runs/gaits-20261206/validation.json).

## Comparison across moving commands

Each average below weights the six fixed moving commands equally: ±0.075, ±0.15, and ±0.30 m/s. Standing and switching are excluded. Mean absolute average yaw takes the absolute value of each trial's signed mean before averaging, so opposite turning biases do not cancel. Mean yaw RMS also captures oscillation. Minimum stance recall is the worst foot in any of those six trials. Use the per-command tables below to inspect individual failures.

| Policy | Moving trials completed | Mean vx RMSE (m/s) | Mean absolute avg yaw (rad/s) | Mean yaw RMS (rad/s) | Mean full-pattern match % | Minimum stance recall % | Reported training min |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| trot-4 | 6/6 | 0.0262 | 0.0126 | 0.0784 | 54.8 | 68.8 | 27.36 |
| bound-4 | 6/6 | 0.0476 | 0.0369 | 0.1206 | 12.6 | 23.3 | 28.13 |
| pace-4 | 6/6 | 0.0403 | 0.0158 | 0.1609 | 17.3 | 52.6 | 27.84 |
| walk-4 | 6/6 | 0.0580 | 0.0463 | 0.1591 | 23.5 | 39.1 | 25.64 |
| trot-2 | 6/6 | 0.0502 | 0.0123 | 0.1361 | 44.7 | 62.8 | 24.82 |
| bound-2 | 6/6 | 0.0656 | 0.0103 | 0.0367 | 34.5 | 65.7 | 25.31 |
| pace-2 | 6/6 | 0.0926 | 0.0399 | 0.2087 | 26.1 | 15.4 | 25.12 |

Training time is the PPO loop's recorded monotonic elapsed counter, including compilation and GPU evaluations but excluding environment setup, ONNX export, and native tests. It is not necessarily uninterrupted calendar time. Full-pattern percentages depend on the gait's desired stance schedule; compare them together with stance recall and velocity tracking.

## Findings

**Recommended nominal baseline: `trot-4`.** It has the lowest mean forward RMSE
(0.0262 m/s), highest full-pattern match (54.8%), and best minimum stance recall
(68.8%) across the six moving-command tests. At +0.15 m/s, it averages +0.1419 m/s
with −0.0015 rad/s yaw; foot contact percentages are 52.6, 69.6, 65.8, and 50.9.
All four feet contribute, although missed stance contacts remain. Use its final
`latest.pkl` as the starting checkpoint for subsequent domain-randomization runs.

The two-command experiments show different tradeoffs:

- **Trot:** sharing diagonal commands increased final forward RMSE from 0.0262
  to 0.0502 m/s and reduced full-pattern match from 54.8% to 44.7%. Mean absolute
  yaw bias is similar, but yaw RMS is higher with two commands.
- **Bound:** sharing front/rear commands reduced mean yaw RMS from 0.1206 to
  0.0367 rad/s and improved minimum stance recall from 23.3% to 65.7%. Forward
  RMSE worsened from 0.0476 to 0.0656 m/s. The paired policy undertracks forward
  commands and overshoots reverse commands: −0.30 m/s produces −0.3936 m/s.
- **Pace:** sharing left/right commands increased forward RMSE from 0.0403 to
  0.0926 m/s and increased yaw drift and oscillation. At −0.30 m/s, the paired
  policy averages only −0.0871 m/s and foot 2 contacts the ground just 9.6% of
  the time. Its higher aggregate contact-pattern score does not resolve these
  tracking and support problems.

**Walk-4** averages about ±0.040 m/s for ±0.075 m/s commands. Faster reverse
motion produces substantial yaw drift: +0.1485 rad/s at −0.30 m/s. Its contact
timing and tracking are weaker than trot-4, despite surviving every final test.

All seven final policies survived all eight 20-second native tests, for **56/56**
completed trials. Survival alone does not establish a clean gait. The initial
contact reward does not fully enforce the intended footfalls; high contact
percentages can also mean a foot fails to swing. These are results from one
training seed per configuration and fixed nominal conditions.

**Training time is on par with the earlier runs.** Trot-4 recorded 27.36 minutes
versus 26.29 minutes for the accepted 2026-12-01 motor-only baseline, about 4%
longer. The seven current runs report 24.82–28.13 minutes each. Pace-4 spans a
recorded pause/resume clock discontinuity: its 27.84-minute monotonic counter
should not be read as uninterrupted calendar duration. Its later steady
throughput was about 12,000 transitions/s; the original training log is retained.

![Velocity, yaw, and foot-contact comparison](runs/gaits-20261206/comparison.png)

![Observed contacts versus desired stance phase at +0.15 m/s](runs/gaits-20261206/contact-phase.png)

## trot-4

15,052,800 saved transitions. Source: [native evaluation](runs/gaits-20261206/trot-4/native-eval.json). Checkpoint: [latest.pkl](runs/gaits-20261206/trot-4/latest.pkl).

| Command vx | Avg vx | vx RMSE | Avg vy | Avg yaw | Yaw RMS | Foot 1 % | Foot 2 % | Foot 3 % | Foot 4 % | Time / result |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| +0.000 | +0.0002 | 0.0023 | -0.0003 | -0.0020 | 0.0098 | 100.0 | 99.9 | 99.9 | 100.0 | 20.00 s / completed |
| +0.075 | +0.0570 | 0.0239 | -0.0002 | -0.0166 | 0.0387 | 55.9 | 80.7 | 71.9 | 53.8 | 20.00 s / completed |
| -0.075 | -0.0674 | 0.0231 | -0.0004 | -0.0105 | 0.0452 | 52.8 | 74.6 | 86.1 | 54.8 | 20.00 s / completed |
| +0.150 | +0.1419 | 0.0257 | -0.0008 | -0.0015 | 0.0277 | 52.6 | 69.6 | 65.8 | 50.9 | 20.00 s / completed |
| -0.150 | -0.1499 | 0.0217 | -0.0024 | -0.0054 | 0.0866 | 43.2 | 70.5 | 71.8 | 51.8 | 20.00 s / completed |
| +0.300 | +0.2926 | 0.0308 | +0.0036 | -0.0119 | 0.1084 | 51.2 | 55.7 | 54.2 | 48.2 | 20.00 s / completed |
| -0.300 | -0.2799 | 0.0320 | -0.0054 | +0.0295 | 0.1639 | 44.9 | 60.8 | 58.8 | 41.2 | 20.00 s / completed |
| switch | -0.0036 | 0.0260 | -0.0004 | -0.0115 | 0.0673 | 80.7 | 86.7 | 87.2 | 80.1 | 20.00 s / completed |

Stance recall is the percentage of scheduled stance samples actually loaded; full-pattern match requires all four feet to match their desired contact state in the same sample.

| Command vx | Stance recall foot 1 % | Foot 2 % | Foot 3 % | Foot 4 % | Full-pattern match % |
| --- | ---: | ---: | ---: | ---: | ---: |
| +0.000 | 100.0 | 99.9 | 99.9 | 100.0 | 99.8 |
| +0.075 | 86.8 | 97.9 | 96.3 | 87.3 | 49.6 |
| -0.075 | 84.4 | 94.5 | 99.4 | 87.6 | 39.5 |
| +0.150 | 86.5 | 99.8 | 89.5 | 84.4 | 61.7 |
| -0.150 | 71.9 | 99.7 | 87.5 | 85.9 | 51.6 |
| +0.300 | 82.0 | 87.1 | 87.4 | 80.6 | 73.6 |
| -0.300 | 74.3 | 85.1 | 74.7 | 68.8 | 52.9 |
| switch | 93.8 | 99.4 | 95.5 | 95.3 | 81.4 |

## bound-4

15,052,800 saved transitions. Source: [native evaluation](runs/gaits-20261206/bound-4/native-eval.json). Checkpoint: [latest.pkl](runs/gaits-20261206/bound-4/latest.pkl).

| Command vx | Avg vx | vx RMSE | Avg vy | Avg yaw | Yaw RMS | Foot 1 % | Foot 2 % | Foot 3 % | Foot 4 % | Time / result |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| +0.000 | +0.0000 | 0.0012 | -0.0003 | -0.0016 | 0.0045 | 100.0 | 100.0 | 100.0 | 100.0 | 20.00 s / completed |
| +0.075 | +0.0346 | 0.0519 | +0.0001 | +0.0207 | 0.0662 | 81.4 | 82.5 | 98.1 | 47.6 | 20.00 s / completed |
| -0.075 | -0.0349 | 0.0551 | -0.0010 | -0.0066 | 0.0768 | 90.6 | 88.7 | 89.4 | 92.9 | 20.00 s / completed |
| +0.150 | +0.1548 | 0.0443 | -0.0038 | +0.0635 | 0.1243 | 76.0 | 53.5 | 83.2 | 27.3 | 20.00 s / completed |
| -0.150 | -0.1398 | 0.0392 | +0.0070 | -0.0073 | 0.1242 | 61.5 | 83.0 | 82.3 | 80.7 | 20.00 s / completed |
| +0.300 | +0.2990 | 0.0364 | -0.0054 | +0.0782 | 0.1651 | 63.4 | 39.9 | 69.4 | 23.7 | 20.00 s / completed |
| -0.300 | -0.3406 | 0.0587 | +0.0055 | -0.0453 | 0.1669 | 57.7 | 49.6 | 62.4 | 36.4 | 20.00 s / completed |
| switch | +0.0009 | 0.0288 | -0.0019 | +0.0055 | 0.0719 | 88.0 | 87.2 | 93.7 | 81.4 | 20.00 s / completed |

Stance recall is the percentage of scheduled stance samples actually loaded; full-pattern match requires all four feet to match their desired contact state in the same sample.

| Command vx | Stance recall foot 1 % | Foot 2 % | Foot 3 % | Foot 4 % | Full-pattern match % |
| --- | ---: | ---: | ---: | ---: | ---: |
| +0.000 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| +0.075 | 84.8 | 76.8 | 97.9 | 57.4 | 9.1 |
| -0.075 | 94.8 | 84.5 | 86.6 | 95.2 | 18.9 |
| +0.150 | 79.0 | 55.3 | 84.4 | 29.3 | 6.7 |
| -0.150 | 69.4 | 94.0 | 92.2 | 77.2 | 20.2 |
| +0.300 | 68.0 | 43.2 | 71.9 | 23.3 | 3.8 |
| -0.300 | 59.8 | 50.9 | 65.7 | 40.1 | 16.6 |
| switch | 93.0 | 91.5 | 95.7 | 85.5 | 65.1 |

## pace-4

15,052,800 saved transitions. Source: [native evaluation](runs/gaits-20261206/pace-4/native-eval.json). Checkpoint: [latest.pkl](runs/gaits-20261206/pace-4/latest.pkl).

| Command vx | Avg vx | vx RMSE | Avg vy | Avg yaw | Yaw RMS | Foot 1 % | Foot 2 % | Foot 3 % | Foot 4 % | Time / result |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| +0.000 | +0.0027 | 0.0063 | -0.0001 | +0.0000 | 0.0093 | 100.0 | 100.0 | 100.0 | 100.0 | 20.00 s / completed |
| +0.075 | +0.0708 | 0.0313 | -0.0007 | -0.0383 | 0.1417 | 75.0 | 83.8 | 88.8 | 37.4 | 20.00 s / completed |
| -0.075 | -0.0888 | 0.0319 | -0.0015 | +0.0028 | 0.0414 | 65.5 | 85.1 | 78.4 | 41.5 | 20.00 s / completed |
| +0.150 | +0.1302 | 0.0515 | -0.0036 | -0.0088 | 0.1632 | 66.0 | 69.4 | 84.1 | 37.3 | 20.00 s / completed |
| -0.150 | -0.1685 | 0.0330 | -0.0049 | -0.0105 | 0.1032 | 60.9 | 77.9 | 70.6 | 40.1 | 20.00 s / completed |
| +0.300 | +0.3326 | 0.0477 | -0.0143 | -0.0157 | 0.2704 | 47.6 | 39.8 | 62.6 | 32.0 | 20.00 s / completed |
| -0.300 | -0.2999 | 0.0464 | -0.0108 | -0.0186 | 0.2451 | 49.7 | 60.0 | 51.9 | 33.2 | 20.00 s / completed |
| switch | -0.0044 | 0.0309 | -0.0012 | -0.0085 | 0.1076 | 85.4 | 88.9 | 90.8 | 74.2 | 20.00 s / completed |

Stance recall is the percentage of scheduled stance samples actually loaded; full-pattern match requires all four feet to match their desired contact state in the same sample.

| Command vx | Stance recall foot 1 % | Foot 2 % | Foot 3 % | Foot 4 % | Full-pattern match % |
| --- | ---: | ---: | ---: | ---: | ---: |
| +0.000 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| +0.075 | 96.3 | 98.4 | 81.9 | 58.7 | 13.5 |
| -0.075 | 94.0 | 89.7 | 66.1 | 66.4 | 4.2 |
| +0.150 | 87.5 | 92.2 | 78.4 | 60.3 | 21.7 |
| -0.150 | 87.2 | 85.7 | 67.9 | 66.4 | 15.5 |
| +0.300 | 68.2 | 54.0 | 73.9 | 52.6 | 21.2 |
| -0.300 | 65.9 | 73.2 | 64.0 | 54.3 | 27.9 |
| switch | 94.3 | 95.6 | 92.8 | 88.9 | 65.5 |

## walk-4

15,052,800 saved transitions. Source: [native evaluation](runs/gaits-20261206/walk-4/native-eval.json). Checkpoint: [latest.pkl](runs/gaits-20261206/walk-4/latest.pkl).

| Command vx | Avg vx | vx RMSE | Avg vy | Avg yaw | Yaw RMS | Foot 1 % | Foot 2 % | Foot 3 % | Foot 4 % | Time / result |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| +0.000 | -0.0002 | 0.0090 | -0.0003 | -0.0002 | 0.0180 | 99.4 | 99.4 | 99.6 | 98.4 | 20.00 s / completed |
| +0.075 | +0.0397 | 0.0553 | -0.0006 | +0.0061 | 0.0356 | 84.6 | 87.2 | 93.5 | 49.6 | 20.00 s / completed |
| -0.075 | -0.0395 | 0.0510 | -0.0015 | +0.0302 | 0.1043 | 54.3 | 95.4 | 60.9 | 54.5 | 20.00 s / completed |
| +0.150 | +0.1220 | 0.0527 | +0.0005 | +0.0034 | 0.0774 | 73.7 | 66.7 | 72.3 | 54.0 | 20.00 s / completed |
| -0.150 | -0.1389 | 0.0572 | -0.0053 | +0.0887 | 0.2034 | 48.3 | 78.6 | 58.4 | 43.2 | 20.00 s / completed |
| +0.300 | +0.2804 | 0.0399 | -0.0161 | +0.0011 | 0.2063 | 71.6 | 48.4 | 53.1 | 52.7 | 20.00 s / completed |
| -0.300 | -0.3245 | 0.0921 | -0.0097 | +0.1485 | 0.3275 | 37.3 | 51.0 | 48.5 | 33.7 | 20.00 s / completed |
| switch | -0.0026 | 0.0406 | -0.0015 | +0.0185 | 0.1031 | 84.6 | 88.1 | 86.2 | 77.8 | 20.00 s / completed |

Stance recall is the percentage of scheduled stance samples actually loaded; full-pattern match requires all four feet to match their desired contact state in the same sample.

| Command vx | Stance recall foot 1 % | Foot 2 % | Foot 3 % | Foot 4 % | Full-pattern match % |
| --- | ---: | ---: | ---: | ---: | ---: |
| +0.000 | 99.4 | 99.4 | 99.6 | 98.4 | 98.3 |
| +0.075 | 94.2 | 99.3 | 95.5 | 65.9 | 35.9 |
| -0.075 | 63.1 | 95.4 | 66.7 | 70.4 | 27.3 |
| +0.150 | 87.3 | 81.6 | 83.3 | 71.0 | 31.4 |
| -0.150 | 53.3 | 84.3 | 62.1 | 53.8 | 16.7 |
| +0.300 | 80.5 | 64.5 | 61.3 | 58.1 | 21.7 |
| -0.300 | 42.6 | 51.6 | 48.5 | 39.1 | 7.9 |
| switch | 89.6 | 92.5 | 90.4 | 86.1 | 65.8 |

## trot-2

15,052,800 saved transitions. Source: [native evaluation](runs/gaits-20261206/trot-2/native-eval.json). Checkpoint: [latest.pkl](runs/gaits-20261206/trot-2/latest.pkl).

| Command vx | Avg vx | vx RMSE | Avg vy | Avg yaw | Yaw RMS | Foot 1 % | Foot 2 % | Foot 3 % | Foot 4 % | Time / result |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| +0.000 | +0.0006 | 0.0078 | +0.0003 | -0.0015 | 0.0342 | 99.6 | 99.4 | 99.7 | 98.7 | 20.00 s / completed |
| +0.075 | +0.0665 | 0.0375 | -0.0001 | +0.0102 | 0.0747 | 55.7 | 53.7 | 68.1 | 68.1 | 20.00 s / completed |
| -0.075 | -0.0322 | 0.0716 | +0.0003 | -0.0101 | 0.0423 | 69.7 | 88.2 | 95.3 | 54.2 | 20.00 s / completed |
| +0.150 | +0.1616 | 0.0300 | -0.0005 | +0.0124 | 0.1189 | 53.0 | 44.6 | 59.1 | 67.9 | 20.00 s / completed |
| -0.150 | -0.1194 | 0.0444 | +0.0022 | +0.0015 | 0.0880 | 55.1 | 63.8 | 77.2 | 46.1 | 20.00 s / completed |
| +0.300 | +0.2728 | 0.0449 | +0.0056 | -0.0036 | 0.3121 | 42.4 | 49.6 | 51.9 | 67.3 | 20.00 s / completed |
| -0.300 | -0.2519 | 0.0730 | -0.0041 | +0.0357 | 0.1807 | 49.1 | 55.1 | 61.7 | 39.0 | 20.00 s / completed |
| switch | +0.0068 | 0.0439 | -0.0001 | +0.0005 | 0.0878 | 81.7 | 83.1 | 87.2 | 80.8 | 20.00 s / completed |

Stance recall is the percentage of scheduled stance samples actually loaded; full-pattern match requires all four feet to match their desired contact state in the same sample.

| Command vx | Stance recall foot 1 % | Foot 2 % | Foot 3 % | Foot 4 % | Full-pattern match % |
| --- | ---: | ---: | ---: | ---: | ---: |
| +0.000 | 99.6 | 99.4 | 99.7 | 98.7 | 98.6 |
| +0.075 | 87.9 | 84.7 | 92.6 | 86.8 | 55.4 |
| -0.075 | 95.2 | 99.0 | 99.4 | 88.4 | 27.0 |
| +0.150 | 88.2 | 73.8 | 92.8 | 84.9 | 59.5 |
| -0.150 | 91.0 | 89.7 | 87.5 | 76.6 | 45.1 |
| +0.300 | 68.4 | 82.1 | 84.9 | 71.0 | 44.1 |
| -0.300 | 78.0 | 78.6 | 68.5 | 62.8 | 36.8 |
| switch | 95.0 | 95.0 | 96.2 | 91.5 | 76.9 |

## bound-2

15,052,800 saved transitions. Source: [native evaluation](runs/gaits-20261206/bound-2/native-eval.json). Checkpoint: [latest.pkl](runs/gaits-20261206/bound-2/latest.pkl).

| Command vx | Avg vx | vx RMSE | Avg vy | Avg yaw | Yaw RMS | Foot 1 % | Foot 2 % | Foot 3 % | Foot 4 % | Time / result |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| +0.000 | -0.0001 | 0.0052 | +0.0000 | +0.0000 | 0.0000 | 100.0 | 100.0 | 100.0 | 100.0 | 20.00 s / completed |
| +0.075 | +0.0338 | 0.0526 | -0.0000 | +0.0001 | 0.0020 | 97.5 | 95.8 | 95.8 | 97.5 | 20.00 s / completed |
| -0.075 | -0.0773 | 0.0302 | -0.0007 | +0.0006 | 0.0083 | 80.6 | 88.1 | 88.2 | 80.7 | 20.00 s / completed |
| +0.150 | +0.0995 | 0.0689 | -0.0000 | -0.0001 | 0.0062 | 93.6 | 86.5 | 86.7 | 93.4 | 20.00 s / completed |
| -0.150 | -0.1882 | 0.0504 | +0.0129 | -0.0279 | 0.0693 | 66.7 | 79.0 | 76.5 | 66.7 | 20.00 s / completed |
| +0.300 | +0.2485 | 0.0837 | +0.0001 | +0.0001 | 0.0176 | 80.8 | 74.2 | 74.1 | 80.5 | 20.00 s / completed |
| -0.300 | -0.3936 | 0.1077 | +0.0272 | -0.0329 | 0.1170 | 62.1 | 61.1 | 59.4 | 60.2 | 20.00 s / completed |
| switch | -0.0193 | 0.0434 | +0.0001 | -0.0002 | 0.0036 | 92.9 | 93.5 | 93.5 | 92.9 | 20.00 s / completed |

Stance recall is the percentage of scheduled stance samples actually loaded; full-pattern match requires all four feet to match their desired contact state in the same sample.

| Command vx | Stance recall foot 1 % | Foot 2 % | Foot 3 % | Foot 4 % | Full-pattern match % |
| --- | ---: | ---: | ---: | ---: | ---: |
| +0.000 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| +0.075 | 96.0 | 100.0 | 100.0 | 96.0 | 27.4 |
| -0.075 | 88.9 | 94.6 | 94.6 | 89.0 | 37.4 |
| +0.150 | 89.5 | 98.7 | 98.7 | 89.2 | 31.3 |
| -0.150 | 66.6 | 85.4 | 81.7 | 66.6 | 35.4 |
| +0.300 | 78.3 | 91.0 | 90.8 | 78.1 | 37.1 |
| -0.300 | 65.7 | 66.3 | 65.8 | 65.7 | 38.1 |
| switch | 94.5 | 97.3 | 97.3 | 94.5 | 73.0 |

## pace-2

15,052,800 saved transitions. Source: [native evaluation](runs/gaits-20261206/pace-2/native-eval.json). Checkpoint: [latest.pkl](runs/gaits-20261206/pace-2/latest.pkl).

| Command vx | Avg vx | vx RMSE | Avg vy | Avg yaw | Yaw RMS | Foot 1 % | Foot 2 % | Foot 3 % | Foot 4 % | Time / result |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| +0.000 | -0.0001 | 0.0011 | +0.0004 | +0.0018 | 0.0028 | 100.0 | 100.0 | 100.0 | 100.0 | 20.00 s / completed |
| +0.075 | +0.0637 | 0.0344 | -0.0013 | +0.0074 | 0.0697 | 86.5 | 85.6 | 88.2 | 79.6 | 20.00 s / completed |
| -0.075 | -0.0230 | 0.0622 | +0.0000 | -0.0326 | 0.1389 | 86.1 | 51.9 | 98.8 | 97.3 | 20.00 s / completed |
| +0.150 | +0.1336 | 0.0360 | -0.0046 | +0.0402 | 0.2006 | 66.2 | 73.0 | 76.1 | 78.7 | 20.00 s / completed |
| -0.150 | -0.0757 | 0.0892 | +0.0007 | -0.0390 | 0.2010 | 70.5 | 25.3 | 86.8 | 82.1 | 20.00 s / completed |
| +0.300 | +0.2074 | 0.1121 | -0.0106 | +0.0721 | 0.3459 | 56.8 | 71.0 | 60.5 | 56.5 | 20.00 s / completed |
| -0.300 | -0.0871 | 0.2219 | +0.0141 | -0.0480 | 0.2962 | 47.8 | 9.6 | 72.4 | 75.9 | 20.00 s / completed |
| switch | +0.0132 | 0.0421 | -0.0008 | -0.0066 | 0.1492 | 88.6 | 79.6 | 92.2 | 91.4 | 20.00 s / completed |

Stance recall is the percentage of scheduled stance samples actually loaded; full-pattern match requires all four feet to match their desired contact state in the same sample.

| Command vx | Stance recall foot 1 % | Foot 2 % | Foot 3 % | Foot 4 % | Full-pattern match % |
| --- | ---: | ---: | ---: | ---: | ---: |
| +0.000 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| +0.075 | 87.3 | 90.3 | 93.6 | 93.5 | 25.7 |
| -0.075 | 98.9 | 73.7 | 98.0 | 95.6 | 21.7 |
| +0.150 | 54.2 | 75.9 | 97.7 | 97.7 | 28.6 |
| -0.150 | 83.9 | 34.8 | 87.7 | 84.9 | 20.7 |
| +0.300 | 56.6 | 79.5 | 87.1 | 84.6 | 35.1 |
| -0.300 | 55.3 | 15.4 | 81.4 | 88.8 | 24.6 |
| switch | 92.4 | 86.7 | 96.5 | 96.7 | 68.6 |

## Run a completed policy

From the repository root, replace `POLICY` with one of: `trot-4`, `bound-4`, `pace-4`, `walk-4`, `trot-2`, `bound-2`, `pace-2`.

```bash
.venv/bin/python experiments/mujoco-rl/play.py \
  experiments/mujoco-rl/runs/gaits-20261206/POLICY/latest.pkl
```

W/S adjust forward/backward speed, Space stops, R resets, and Esc closes the viewer.

## Historical references

The accepted motor-only baseline and its randomized fine-tune are included for context. Both tables below use nominal native evaluation. The randomized policy received 15,052,800 additional transitions after the baseline's 15,052,800. These policies used the legacy model and lacked actor phase inputs and explicit stance rewards; differences from the new runs cannot be attributed to gait alone.

## Motor-only baseline — 2026-12-01

15,052,800 saved transitions. Source: [native evaluation](runs/no-imu-forward-20261201/native-eval.json). Legacy 4.045104 kg model; physical parameters differ from the current experiments.

| Command vx | Avg vx | vx RMSE | Avg vy | Avg yaw | Yaw RMS | Foot 1 % | Foot 2 % | Foot 3 % | Foot 4 % | Time / result |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| +0.000 | -0.0000 | 0.0047 | -0.0002 | -0.0006 | 0.0125 | 100.0 | 0.9 | 100.0 | 79.4 | 20.00 s / completed |
| +0.075 | +0.0389 | 0.0504 | -0.0049 | -0.0235 | 0.1074 | 93.6 | 58.9 | 96.9 | 0.8 | 20.00 s / completed |
| -0.075 | -0.0040 | 0.0727 | -0.0006 | +0.0027 | 0.0312 | 100.0 | 70.8 | 100.0 | 73.3 | 20.00 s / completed |
| +0.150 | +0.1525 | 0.0344 | -0.0072 | -0.0130 | 0.1510 | 74.1 | 40.8 | 92.4 | 0.3 | 20.00 s / completed |
| -0.150 | -0.1218 | 0.0465 | -0.0159 | +0.0094 | 0.1563 | 83.5 | 50.2 | 91.1 | 0.2 | 20.00 s / completed |
| +0.300 | +0.2980 | 0.0277 | -0.0037 | -0.0119 | 0.1908 | 66.2 | 30.9 | 85.4 | 9.5 | 20.00 s / completed |
| -0.300 | -0.2776 | 0.0503 | -0.0175 | -0.0093 | 0.1855 | 73.2 | 42.4 | 78.4 | 0.0 | 20.00 s / completed |
| switch | -0.0038 | 0.0286 | -0.0015 | +0.0003 | 0.1007 | 92.3 | 47.2 | 96.4 | 16.0 | 20.00 s / completed |

## All-randomizations fine-tune — 2026-12-01

30,105,600 saved transitions. Source: [native evaluation](runs/no-imu-dr-all-20261201/nominal-eval.json). Legacy 4.045104 kg model; physical parameters differ from the current experiments.

| Command vx | Avg vx | vx RMSE | Avg vy | Avg yaw | Yaw RMS | Foot 1 % | Foot 2 % | Foot 3 % | Foot 4 % | Time / result |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| +0.000 | -0.0005 | 0.0012 | -0.0002 | -0.0011 | 0.0025 | 100.0 | 100.0 | 100.0 | 100.0 | 20.00 s / completed |
| +0.075 | +0.0596 | 0.0334 | +0.0032 | +0.0243 | 0.0848 | 75.4 | 61.9 | 86.7 | 73.2 | 20.00 s / completed |
| -0.075 | -0.0655 | 0.0270 | +0.0059 | -0.0100 | 0.0664 | 88.4 | 78.4 | 97.0 | 89.9 | 20.00 s / completed |
| +0.150 | +0.1589 | 0.0301 | -0.0001 | +0.0248 | 0.0925 | 77.0 | 67.4 | 56.9 | 77.5 | 20.00 s / completed |
| -0.150 | -0.1578 | 0.0329 | -0.0046 | +0.0379 | 0.0971 | 76.8 | 60.4 | 95.2 | 69.2 | 20.00 s / completed |
| +0.300 | +0.2968 | 0.0300 | -0.0060 | +0.0980 | 0.1767 | 64.7 | 56.4 | 36.9 | 65.8 | 20.00 s / completed |
| -0.300 | -0.2894 | 0.0462 | +0.0111 | -0.0380 | 0.1643 | 69.6 | 47.5 | 70.0 | 65.4 | 20.00 s / completed |
| switch | +0.0008 | 0.0253 | -0.0018 | +0.0179 | 0.0784 | 69.8 | 86.7 | 89.3 | 89.3 | 20.00 s / completed |

## Interpretation

Compare average vx with the requested command and use vx RMSE to detect variation. Average yaw shows directional drift; yaw RMS shows its magnitude including oscillation. Low stance recall identifies unloaded feet during their intended support phase. High overall contact percentages alone can also mean a foot never swings.

These are deterministic tests of one training seed per configuration. A fall shortens the averaging window and makes that row less comparable to a complete test. The foot-only collision approximation and nominal tests do not establish hardware robustness.

Rebuild this document:

```bash
.venv/bin/python experiments/mujoco-rl/report_gaits.py experiments/mujoco-rl/runs/gaits-20261206
```
