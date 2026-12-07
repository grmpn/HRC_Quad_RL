# Trot-4 duty-factor and randomization experiments

Updated 2026-12-07 06:27 UTC; suite **running**.

Three fresh nominal policies use duty factors 0.55, 0.65, and 0.60, all with seed 1. The original duty-0.60 policy used seed 0. Each fresh run requests 15M transitions. The mild and aggressive DR branches independently warm-start the original 15,052,800-step trot-4 policy and each request 15M additional transitions, with seed/domain seed 1 and learning rate 1e-4. PPO rounds budgets to complete batches. Optimizers restart for fine-tuning.

All runs retain the 3.9 kg hardware model, four independent hip actions, motor-only 67-input phase-aware actor, speed-dependent cadence, rewards, 512 training environments, 2 ms physics, 20 ms control, and 128/128/128 networks. The critic has 155 nominal or 223 randomized inputs. Model XML and historical checkpoints are preserved.

One new seed tests sensitivity to initialization; it cannot establish statistical reproducibility. The duty-factor comparison controls the seed. DR branches have twice the total training budget of the nominal reference, so improvements are not solely attributable to randomization.

Records: [suite.json](runs/trot-repeat-20261207/suite.json). Baseline: [original checkpoint](runs/gaits-20261206/trot-4/latest.pkl). Exact source hashes, commands, checkpoint ancestry, and randomization ranges are retained.

## Training status

| Run | Duty | Training profile | Status | Saved transitions | Added transitions | PPO minutes |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| trot-4-duty055 | 0.55 | nominal | complete | 15,052,800 | 15,052,800 | 27.54 |
| trot-4-duty065 | 0.65 | nominal | complete | 15,052,800 | 15,052,800 | 27.69 |
| trot-4-duty060 | 0.60 | nominal | training | pending | pending | pending |
| trot-4-dr-mild | 0.60 | mild | pending | pending | pending | pending |
| trot-4-dr-aggressive | 0.60 | aggressive | pending | pending | pending | pending |

PPO timing includes compilation and GPU evaluation, excluding physical-model pool setup and native tests.

## Randomization ranges

Uniform physical/calibration parameters remain fixed within an episode. Encoder zero error affects both measured hip angle and servo position error; it is not resampled as white noise. Both foot and floor friction are changed together. Passive spring parameters and joint limits remain unchanged.

| Property | Previous mild profile | Aggressive profile |
| --- | --- | --- |
| Sliding friction | 0.6–1.2 | 0.3–1.5 |
| Hip encoder zero offset | ±0.01 rad (±0.57°) | ±3° |
| q/dq/torque noise σ | 0.003 rad / 0.05 rad/s / 0.1 N m | 0.006 rad / 0.1 rad/s / 0.2 N m |
| Total additional action + observation delay | 0–10 ms | 0–16 ms |
| Torso / leg mass and inertia factors | 0.9–1.1 / 0.95–1.05 | 0.8–1.2 / 0.9–1.1 |
| Torso COM x/y/z offset | ±5/5/3 mm | ±10/10/5 mm |
| Motor kp and kd factors | 0.9–1.1 | 0.8–1.2 |
| Torque-limit factor | 0.9–1.0 | 0.8–1.0 |
| Viscous damping / hip armature factors | 0.8–1.2 / 0.9–1.1 | 0.6–1.4 / 0.8–1.2 |
| Added hip / knee Coulomb friction | 0.01–0.05 / 0.002–0.01 N m | 0.005–0.08 / 0.001–0.02 N m |
| Contact time-constant / damping-ratio factors | 0.8–1.2 / 0.9–1.1 | 0.6–1.4 / 0.8–1.2 |
| Floor roll/pitch | ±2° | ±3° |
| Torque bias / scale | ±0.2 N m / 0.95–1.05 | ±0.4 N m / 0.9–1.1 |
| Initial hip / base roll-pitch offset | ±0.02 rad / ±2° | ±0.04 rad / ±3° |
| Horizontal pushes | 1–3 N | 2–5 N |

Pushes last 0.1 s and recur every 3–6 s in both profiles. Each training pool contains 512 domains; GPU evaluation uses 64 independent domains (domain seed + 10000). Native tests use fresh seeds 20001–20016, paired across policies and profiles. The aggressive ranges are stress-test assumptions, not measured hardware distributions.

## Native evaluation

Every trial requests 20 seconds: stand, ±0.075, ±0.15, ±0.30 m/s, and stop/forward/stop/reverse/stop. Averages include startup and stop at a fall. Moving metrics weight the six constant nonzero commands equally. Signed mean yaw can hide oscillation, so yaw RMS is reported too. Contact means force magnitude >1 N. Whole-pattern match checks all four feet together against each policy's duty schedule; different duties have different contact targets. Minimum stance recall is the worst foot/trial.

### Nominal conditions

| Policy | Survived | Moving vx RMSE | Mean absolute avg yaw | Mean yaw RMS | Full-pattern % | Minimum stance recall % | Data |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| original-trot-4 | 8/8 | 0.02622 | 0.01260 | 0.07840 | 54.82 | 68.84 | [JSON](runs/gaits-20261206/trot-4/native-eval.json) |
| trot-4-duty055 | 8/8 | 0.02776 | 0.01092 | 0.07574 | 61.02 | 77.38 | [JSON](runs/trot-repeat-20261207/trot-4-duty055/native-eval.json) |
| trot-4-duty065 | 8/8 | 0.03406 | 0.02434 | 0.11278 | 53.35 | 58.32 | [JSON](runs/trot-repeat-20261207/trot-4-duty065/native-eval.json) |
| trot-4-duty060 | pending | — | — | — | — | — | — |
| trot-4-dr-mild | pending | — | — | — | — | — | — |
| trot-4-dr-aggressive | pending | — | — | — | — | — | — |

### Mild conditions

| Policy | Survived | Moving vx RMSE | Mean absolute avg yaw | Mean yaw RMS | Full-pattern % | Minimum stance recall % | Data |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| original-trot-4 | pending | — | — | — | — | — | — |
| trot-4-dr-mild | pending | — | — | — | — | — | — |
| trot-4-dr-aggressive | pending | — | — | — | — | — | — |

### Aggressive conditions

| Policy | Survived | Moving vx RMSE | Mean absolute avg yaw | Mean yaw RMS | Full-pattern % | Minimum stance recall % | Data |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| original-trot-4 | pending | — | — | — | — | — | — |
| trot-4-dr-mild | pending | — | — | — | — | — | — |
| trot-4-dr-aggressive | pending | — | — | — | — | — | — |

### original-trot-4: nominal commands

| Command | Avg vx | vx RMSE | Avg vy | Avg yaw | Yaw RMS | Foot 1 % | Foot 2 % | Foot 3 % | Foot 4 % | Pattern % | Duration / result |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| +0.000 | +0.0002 | 0.0023 | -0.0003 | -0.0020 | 0.0098 | 100.0 | 99.9 | 99.9 | 100.0 | 99.8 | 20.00 s / completed |
| +0.075 | +0.0570 | 0.0239 | -0.0002 | -0.0166 | 0.0387 | 55.9 | 80.7 | 71.9 | 53.8 | 49.6 | 20.00 s / completed |
| -0.075 | -0.0674 | 0.0231 | -0.0004 | -0.0105 | 0.0452 | 52.8 | 74.6 | 86.1 | 54.8 | 39.5 | 20.00 s / completed |
| +0.150 | +0.1419 | 0.0257 | -0.0008 | -0.0015 | 0.0277 | 52.6 | 69.6 | 65.8 | 50.9 | 61.7 | 20.00 s / completed |
| -0.150 | -0.1499 | 0.0217 | -0.0024 | -0.0054 | 0.0866 | 43.2 | 70.5 | 71.8 | 51.8 | 51.6 | 20.00 s / completed |
| +0.300 | +0.2926 | 0.0308 | +0.0036 | -0.0119 | 0.1084 | 51.2 | 55.7 | 54.2 | 48.2 | 73.6 | 20.00 s / completed |
| -0.300 | -0.2799 | 0.0320 | -0.0054 | +0.0295 | 0.1639 | 44.9 | 60.8 | 58.8 | 41.2 | 52.9 | 20.00 s / completed |
| switch | -0.0036 | 0.0260 | -0.0004 | -0.0115 | 0.0673 | 80.7 | 86.7 | 87.2 | 80.1 | 81.4 | 20.00 s / completed |

Foot order: 1 rear right, 2 front right, 3 front left, 4 rear left.

### trot-4-duty055: nominal commands

| Command | Avg vx | vx RMSE | Avg vy | Avg yaw | Yaw RMS | Foot 1 % | Foot 2 % | Foot 3 % | Foot 4 % | Pattern % | Duration / result |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| +0.000 | +0.0004 | 0.0034 | -0.0000 | +0.0021 | 0.0273 | 99.7 | 99.6 | 99.9 | 99.9 | 99.5 | 20.00 s / completed |
| +0.075 | +0.0678 | 0.0207 | -0.0003 | -0.0132 | 0.0409 | 58.8 | 82.3 | 69.6 | 49.7 | 51.1 | 20.00 s / completed |
| -0.075 | -0.0695 | 0.0206 | -0.0001 | -0.0234 | 0.0544 | 52.8 | 68.3 | 87.1 | 53.0 | 50.3 | 20.00 s / completed |
| +0.150 | +0.1505 | 0.0219 | +0.0020 | +0.0002 | 0.0748 | 49.9 | 64.9 | 53.6 | 50.3 | 70.4 | 20.00 s / completed |
| -0.150 | -0.1393 | 0.0195 | -0.0017 | +0.0095 | 0.0692 | 45.7 | 72.5 | 71.9 | 49.5 | 53.8 | 20.00 s / completed |
| +0.300 | +0.2810 | 0.0255 | -0.0014 | +0.0043 | 0.1280 | 56.6 | 55.3 | 46.9 | 49.2 | 80.1 | 20.00 s / completed |
| -0.300 | -0.2554 | 0.0585 | -0.0021 | +0.0149 | 0.0873 | 44.8 | 61.7 | 55.0 | 45.2 | 60.4 | 20.00 s / completed |
| switch | +0.0013 | 0.0201 | -0.0003 | +0.0055 | 0.0558 | 80.4 | 85.2 | 84.4 | 78.8 | 83.2 | 20.00 s / completed |

Foot order: 1 rear right, 2 front right, 3 front left, 4 rear left.

### trot-4-duty065: nominal commands

| Command | Avg vx | vx RMSE | Avg vy | Avg yaw | Yaw RMS | Foot 1 % | Foot 2 % | Foot 3 % | Foot 4 % | Pattern % | Duration / result |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| +0.000 | -0.0004 | 0.0042 | -0.0006 | -0.0037 | 0.0225 | 99.9 | 99.9 | 99.8 | 99.5 | 99.3 | 20.00 s / completed |
| +0.075 | +0.0591 | 0.0508 | +0.0001 | -0.0339 | 0.0492 | 67.3 | 71.2 | 44.5 | 62.9 | 34.9 | 20.00 s / completed |
| -0.075 | -0.0588 | 0.0239 | -0.0004 | +0.0336 | 0.0613 | 62.5 | 90.5 | 70.2 | 55.9 | 49.2 | 20.00 s / completed |
| +0.150 | +0.1545 | 0.0316 | -0.0029 | +0.0038 | 0.0751 | 47.7 | 62.3 | 57.3 | 54.0 | 63.8 | 20.00 s / completed |
| -0.150 | -0.1445 | 0.0334 | +0.0021 | +0.0027 | 0.1126 | 55.1 | 60.1 | 64.6 | 54.8 | 59.1 | 20.00 s / completed |
| +0.300 | +0.2946 | 0.0223 | -0.0010 | +0.0050 | 0.1410 | 51.6 | 49.4 | 55.7 | 54.4 | 63.6 | 20.00 s / completed |
| -0.300 | -0.2924 | 0.0424 | +0.0046 | -0.0670 | 0.2375 | 50.3 | 44.6 | 53.4 | 46.6 | 49.5 | 20.00 s / completed |
| switch | -0.0009 | 0.0214 | -0.0001 | -0.0033 | 0.0635 | 82.3 | 81.9 | 85.8 | 80.7 | 82.8 | 20.00 s / completed |

Foot order: 1 rear right, 2 front right, 3 front left, 4 rear left.

![comparison](runs/trot-repeat-20261207/comparison.png)

![robustness](runs/trot-repeat-20261207/robustness.png)
