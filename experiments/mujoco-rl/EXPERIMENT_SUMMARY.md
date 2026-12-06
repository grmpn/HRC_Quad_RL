# Master locomotion experiment summary

Updated 2026-12-06 23:11 UTC.

The current comparison trains seven fresh policies on the 3.9 kg hardware model, with no domain randomization and 15 million requested transitions per policy. Each uses the phase-aware actor, forward tracking, lateral/yaw penalties, and explicit stance/swing contact reward. PPO rounds the budget to full batches.

Each native MuJoCo test starts from the fixed settled pose and requests 20 seconds. The averages include startup and all samples until completion or a fall. Forward and lateral velocity are whole-robot COM velocities in the nose frame (m/s); yaw is signed yaw rate (rad/s), with zero commanded yaw. Yaw RMS is also shown because a signed average can hide oscillation. Contact is force magnitude >1 N at the end of each 20 ms control interval.

Foot order: **1 rear right, 2 front right, 3 front left, 4 rear left**. Contact percentages are fractions of all observed samples, not desired stance fractions. The switching test uses equal segments: stop, +0.15, stop, −0.15, stop m/s. Its row reports the average over that entire sequence.

## Current experiment status

| Policy | Actions | State | Saved transitions | Native tests survived |
| --- | ---: | --- | ---: | ---: |
| trot-4 | 4 | complete | 15,052,800 | 8/8 |
| bound-4 | 4 | training | — | pending |
| pace-4 | 4 | pending | — | pending |
| walk-4 | 4 | pending | — | pending |
| trot-2 | 2 | pending | — | pending |
| bound-2 | 2 | pending | — | pending |
| pace-2 | 2 | pending | — | pending |

Suite records: [suite.json](runs/gaits-20261206/suite.json). Results below appear only after native evaluation completes.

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

Pending training and native evaluation.

## pace-4

Pending training and native evaluation.

## walk-4

Pending training and native evaluation.

## trot-2

Pending training and native evaluation.

## bound-2

Pending training and native evaluation.

## pace-2

Pending training and native evaluation.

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
