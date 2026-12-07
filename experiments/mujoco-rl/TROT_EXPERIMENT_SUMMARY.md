# Trot-4 duty-factor and randomization experiments

Updated 2026-12-07 08:15 UTC; suite **complete**.

Three fresh nominal policies use duty factors 0.55, 0.65, and 0.60, all with seed 1. The original duty-0.60 policy used seed 0. Each fresh run requests 15M transitions. The mild and aggressive DR branches independently warm-start the original 15,052,800-step trot-4 policy and each request 15M additional transitions, with seed/domain seed 1 and learning rate 1e-4. PPO rounds budgets to complete batches. Optimizers restart for fine-tuning.

All runs retain the 3.9 kg hardware model, four independent hip actions, motor-only 67-input phase-aware actor, speed-dependent cadence, rewards, 512 training environments, 2 ms physics, 20 ms control, and 128/128/128 networks. The critic has 155 nominal or 223 randomized inputs. Model XML and historical checkpoints are preserved.

One new seed tests sensitivity to initialization; it cannot establish statistical reproducibility. The duty-factor comparison controls the seed. DR branches have twice the total training budget of the nominal reference, so improvements are not solely attributable to randomization.

Records: [suite.json](runs/trot-repeat-20261207/suite.json). Baseline: [original checkpoint](runs/gaits-20261206/trot-4/latest.pkl). Exact source hashes, commands, checkpoint ancestry, and randomization ranges are retained.

## Training status

| Run | Duty | Training profile | Status | Saved transitions | Added transitions | PPO minutes |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| trot-4-duty055 | 0.55 | nominal | complete | 15,052,800 | 15,052,800 | 27.54 |
| trot-4-duty065 | 0.65 | nominal | complete | 15,052,800 | 15,052,800 | 27.69 |
| trot-4-duty060 | 0.60 | nominal | complete | 15,052,800 | 15,052,800 | 24.77 |
| trot-4-dr-mild | 0.60 | mild | complete | 30,105,600 | 15,052,800 | 31.58 |
| trot-4-dr-aggressive | 0.60 | aggressive | complete | 30,105,600 | 15,052,800 | 33.94 |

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
| trot-4-duty060 | 8/8 | 0.02271 | 0.01144 | 0.06453 | 62.68 | 75.83 | [JSON](runs/trot-repeat-20261207/trot-4-duty060/native-eval.json) |
| trot-4-dr-mild | 8/8 | 0.02569 | 0.00966 | 0.06548 | 61.05 | 75.88 | [JSON](runs/trot-repeat-20261207/trot-4-dr-mild/native-eval.json) |
| trot-4-dr-aggressive | 8/8 | 0.02763 | 0.02152 | 0.08842 | 50.68 | 52.65 | [JSON](runs/trot-repeat-20261207/trot-4-dr-aggressive/native-eval.json) |

### Mild conditions

| Policy | Survived | Moving vx RMSE | Mean absolute avg yaw | Mean yaw RMS | Full-pattern % | Minimum stance recall % | Data |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| original-trot-4 | 123/128 | 0.05652 | 0.02323 | 0.11265 | 45.47 | 3.33 | [JSON](runs/trot-repeat-20261207/reference/mild-eval.json) |
| trot-4-dr-mild | 128/128 | 0.03084 | 0.01569 | 0.07684 | 56.10 | 60.47 | [JSON](runs/trot-repeat-20261207/trot-4-dr-mild/mild-eval.json) |
| trot-4-dr-aggressive | 128/128 | 0.03555 | 0.01921 | 0.09698 | 48.98 | 18.38 | [JSON](runs/trot-repeat-20261207/trot-4-dr-aggressive/mild-eval.json) |

trot-4-dr-mild: paired full-duration vx RMSE **0.04310 → 0.02737 m/s** over 123 shared surviving trials; 5 recovered failures and 0 survival regressions.

trot-4-dr-aggressive: paired full-duration vx RMSE **0.04310 → 0.02980 m/s** over 123 shared surviving trials; 5 recovered failures and 0 survival regressions.

### Aggressive conditions

| Policy | Survived | Moving vx RMSE | Mean absolute avg yaw | Mean yaw RMS | Full-pattern % | Minimum stance recall % | Data |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| original-trot-4 | 112/128 | 0.09704 | 0.03454 | 0.18479 | 34.60 | 0.00 | [JSON](runs/trot-repeat-20261207/reference/aggressive-eval.json) |
| trot-4-dr-mild | 124/128 | 0.06137 | 0.02423 | 0.12107 | 43.15 | 31.58 | [JSON](runs/trot-repeat-20261207/trot-4-dr-mild/aggressive-eval.json) |
| trot-4-dr-aggressive | 127/128 | 0.05562 | 0.02489 | 0.12197 | 42.84 | 30.63 | [JSON](runs/trot-repeat-20261207/trot-4-dr-aggressive/aggressive-eval.json) |

trot-4-dr-mild: paired full-duration vx RMSE **0.06397 → 0.04784 m/s** over 112 shared surviving trials; 12 recovered failures and 0 survival regressions.

trot-4-dr-aggressive: paired full-duration vx RMSE **0.06397 → 0.04132 m/s** over 112 shared surviving trials; 15 recovered failures and 0 survival regressions.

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

### trot-4-duty060: nominal commands

| Command | Avg vx | vx RMSE | Avg vy | Avg yaw | Yaw RMS | Foot 1 % | Foot 2 % | Foot 3 % | Foot 4 % | Pattern % | Duration / result |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| +0.000 | -0.0022 | 0.0188 | +0.0000 | +0.0009 | 0.0391 | 97.8 | 98.3 | 97.9 | 98.1 | 96.2 | 20.00 s / completed |
| +0.075 | +0.0648 | 0.0223 | +0.0002 | -0.0064 | 0.0297 | 51.3 | 65.9 | 70.6 | 54.3 | 64.3 | 20.00 s / completed |
| -0.075 | -0.0743 | 0.0186 | +0.0003 | -0.0178 | 0.0346 | 55.7 | 61.2 | 91.8 | 63.5 | 45.8 | 20.00 s / completed |
| +0.150 | +0.1522 | 0.0206 | -0.0025 | +0.0039 | 0.0875 | 47.1 | 55.0 | 57.7 | 51.4 | 71.5 | 20.00 s / completed |
| -0.150 | -0.1614 | 0.0251 | -0.0000 | -0.0173 | 0.0413 | 52.0 | 61.2 | 73.3 | 50.5 | 60.6 | 20.00 s / completed |
| +0.300 | +0.3013 | 0.0189 | -0.0028 | +0.0096 | 0.1015 | 52.3 | 49.3 | 54.2 | 53.0 | 73.8 | 20.00 s / completed |
| -0.300 | -0.3042 | 0.0307 | +0.0021 | -0.0137 | 0.0925 | 45.9 | 59.2 | 60.1 | 48.4 | 60.1 | 20.00 s / completed |
| switch | -0.0059 | 0.0357 | -0.0006 | -0.0006 | 0.0957 | 78.2 | 79.5 | 84.2 | 76.7 | 78.8 | 20.00 s / completed |

Foot order: 1 rear right, 2 front right, 3 front left, 4 rear left.

### trot-4-dr-mild: nominal commands

| Command | Avg vx | vx RMSE | Avg vy | Avg yaw | Yaw RMS | Foot 1 % | Foot 2 % | Foot 3 % | Foot 4 % | Pattern % | Duration / result |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| +0.000 | +0.0018 | 0.0115 | -0.0002 | -0.0048 | 0.0173 | 100.0 | 99.7 | 99.9 | 100.0 | 99.7 | 20.00 s / completed |
| +0.075 | +0.0724 | 0.0211 | -0.0000 | -0.0003 | 0.0336 | 56.7 | 62.7 | 70.3 | 54.0 | 61.7 | 20.00 s / completed |
| -0.075 | -0.0717 | 0.0209 | +0.0003 | +0.0023 | 0.0289 | 52.5 | 78.1 | 83.5 | 57.4 | 48.2 | 20.00 s / completed |
| +0.150 | +0.1558 | 0.0247 | -0.0001 | -0.0110 | 0.0585 | 48.3 | 62.4 | 61.7 | 51.4 | 63.8 | 20.00 s / completed |
| -0.150 | -0.1509 | 0.0226 | -0.0012 | +0.0137 | 0.0674 | 48.2 | 67.9 | 72.8 | 49.7 | 58.6 | 20.00 s / completed |
| +0.300 | +0.3087 | 0.0260 | +0.0020 | -0.0129 | 0.0915 | 52.9 | 53.5 | 50.5 | 50.6 | 73.9 | 20.00 s / completed |
| -0.300 | -0.2947 | 0.0387 | -0.0024 | +0.0178 | 0.1130 | 48.5 | 60.8 | 61.9 | 45.3 | 60.1 | 20.00 s / completed |
| switch | +0.0015 | 0.0263 | -0.0005 | -0.0121 | 0.0614 | 79.7 | 86.5 | 87.6 | 79.1 | 81.8 | 20.00 s / completed |

Foot order: 1 rear right, 2 front right, 3 front left, 4 rear left.

### trot-4-dr-aggressive: nominal commands

| Command | Avg vx | vx RMSE | Avg vy | Avg yaw | Yaw RMS | Foot 1 % | Foot 2 % | Foot 3 % | Foot 4 % | Pattern % | Duration / result |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| +0.000 | +0.0013 | 0.0060 | -0.0000 | +0.0002 | 0.0026 | 100.0 | 99.9 | 99.9 | 100.0 | 99.9 | 20.00 s / completed |
| +0.075 | +0.0708 | 0.0231 | +0.0000 | +0.0004 | 0.0417 | 51.4 | 64.2 | 69.5 | 51.7 | 66.0 | 20.00 s / completed |
| -0.075 | -0.0770 | 0.0240 | -0.0006 | +0.0078 | 0.0399 | 45.9 | 82.9 | 82.9 | 58.3 | 34.7 | 20.00 s / completed |
| +0.150 | +0.1505 | 0.0295 | +0.0019 | -0.0070 | 0.0854 | 47.1 | 63.2 | 61.5 | 53.2 | 62.5 | 20.00 s / completed |
| -0.150 | -0.1589 | 0.0323 | -0.0029 | +0.0452 | 0.1004 | 40.5 | 74.7 | 64.7 | 58.7 | 52.0 | 20.00 s / completed |
| +0.300 | +0.2928 | 0.0244 | +0.0036 | -0.0060 | 0.1418 | 57.1 | 49.7 | 50.9 | 69.8 | 30.8 | 20.00 s / completed |
| -0.300 | -0.3021 | 0.0325 | -0.0021 | +0.0627 | 0.1213 | 43.8 | 63.0 | 55.4 | 46.6 | 58.1 | 20.00 s / completed |
| switch | -0.0010 | 0.0253 | -0.0004 | +0.0093 | 0.0607 | 78.9 | 86.2 | 86.6 | 80.6 | 81.0 | 20.00 s / completed |

Foot order: 1 rear right, 2 front right, 3 front left, 4 rear left.

## Findings

The nominal repeat supports the original trot result. Duty 0.60 with seed 1
survives all eight native trials and improves the moving-command averages over
seed 0: forward RMSE 0.02622 → 0.02271 m/s, yaw RMS 0.07840 → 0.06453 rad/s,
and whole-pattern match 54.82% → 62.68%. Learning was faster with seed 1:
at 5M steps its moving RMSE was 0.06855 versus 0.13575 m/s, and at 10M it was
0.03582 versus 0.06736. These two seeds support repeatability of the strong
final trot performance, but do not establish a statistical success rate.

Among the three fresh seed-1 runs, duty 0.60 has the lowest moving-command
RMSE and yaw RMS and the highest mean contact-pattern match. Duty 0.55 is
close in tracking and has slightly stronger worst-foot stance recall (77.38%
versus 75.83%). Duty 0.65 is weaker on those aggregate metrics, although its
mean speed at fast reverse is closer to the command than duty 0.55's.
Contact-match targets differ with duty factor, so their percentages are not
an identical classification task. All 24 final nominal trials survive.

The new duty-0.60 policy has a stopping tradeoff: standing vx RMSE is 0.01882
m/s versus 0.00234 for the original, and switching RMSE is 0.03566 versus
0.02602. Duty 0.55 has standing/switching RMSE 0.00335/0.02011 m/s. Thus the
new 0.60 run is strongest on steady moving commands, while 0.55 is the more
balanced new nominal candidate when stopping matters. The original checkpoint
remains the common starting point for both DR branches as specified.

Both DR branches completed 15,052,800 additional transitions. Their held-out
survival results are:

| Evaluation profile | Original | Mild DR | Aggressive DR |
| --- | ---: | ---: | ---: |
| Mild | 123/128 | 128/128 | 128/128 |
| Aggressive | 112/128 | 124/128 | 127/128 |

Paired full-duration comparisons confirm tracking gains without relying on
shortened failed trials. On the 123 mild-domain trials all policies completed,
all-command vx RMSE fell from 0.04310 m/s to 0.02737 with mild DR (36.5% lower)
and 0.02980 with aggressive DR (30.9% lower). On the 112 shared surviving
aggressive-domain trials, it fell from 0.06397 to 0.04784 (25.2% lower) and
0.04132 (35.4% lower), respectively. Neither fine-tune introduced a survival
regression relative to the original on either sampled test distribution.

Mild DR is the better default for nominal/mild conditions in this comparison:
its moving RMSE is 0.02569 nominal and 0.03084 on mild domains, versus
0.02763 and 0.03555 for aggressive DR. It also retains stronger nominal contact
timing (61.05% whole-pattern match versus 50.68%) and lower yaw RMS
(0.06548 versus 0.08842 rad/s).

Aggressive DR is preferable when the broader friction/calibration uncertainties
are relevant. On aggressive domains it reduces moving RMSE from mild DR’s
0.06137 to 0.05562 m/s and recovers three of its four failed trials. Restricting
the comparison to their 124 shared surviving trials, all-command RMSE improves
from 0.04903 to 0.04340 m/s (11.5%). On mild domains it instead increases
all-command RMSE by 9.9%. This is a robustness tradeoff, not a uniform improvement.

The remaining failure is +0.30 m/s on aggressive seed 20009. The original falls
at 1.80 s, mild DR at 4.22 s, and aggressive DR at 13.14 s; none completes the
20-second trial. The stronger profile changes several uncertainties together,
so this experiment does not isolate the effects of friction and encoder offsets.
These are simulation results within the stated distributions, not hardware validation.

### Learning speed of the nominal policies

Moving-command RMSE in m/s; every intermediate trial here survived. Sources
and hashes are retained in `runs/trot-repeat-20261207/learning-curve.json`,
along with the underlying intermediate native evaluations.

| Policy | 5,017,600 steps | 10,035,200 steps | 15,052,800 steps |
| --- | ---: | ---: | ---: |
| original-trot-4 | 0.13575 | 0.06736 | 0.02622 |
| trot-4-duty055 | 0.05746 | 0.04286 | 0.02776 |
| trot-4-duty065 | 0.06634 | 0.04421 | 0.03406 |
| trot-4-duty060 | 0.06855 | 0.03582 | 0.02271 |

### Mild domains by command

Each entry uses the same 16 domain seeds. RMSE averages include trials that
end at a fall; consult the paired full-duration comparison above for a
duration-controlled estimate. Units are m/s.

| Command | Original survived | Mild DR survived | Aggressive DR survived | Original RMSE | Mild DR RMSE | Aggressive DR RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| +0.000 | 16/16 | 16/16 | 16/16 | 0.00473 | 0.00997 | 0.00529 |
| +0.075 | 16/16 | 16/16 | 16/16 | 0.03577 | 0.02322 | 0.02637 |
| -0.075 | 16/16 | 16/16 | 16/16 | 0.03725 | 0.02598 | 0.02732 |
| +0.150 | 16/16 | 16/16 | 16/16 | 0.04601 | 0.02695 | 0.03634 |
| -0.150 | 15/16 | 16/16 | 16/16 | 0.05008 | 0.03070 | 0.03651 |
| +0.300 | 13/16 | 16/16 | 16/16 | 0.08718 | 0.03436 | 0.03904 |
| -0.300 | 15/16 | 16/16 | 16/16 | 0.08286 | 0.04380 | 0.04773 |
| switch | 16/16 | 16/16 | 16/16 | 0.03687 | 0.02854 | 0.02699 |

### Aggressive domains by command

Each entry uses the same 16 domain seeds. RMSE averages include trials that
end at a fall; consult the paired full-duration comparison above for a
duration-controlled estimate. Units are m/s.

| Command | Original survived | Mild DR survived | Aggressive DR survived | Original RMSE | Mild DR RMSE | Aggressive DR RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| +0.000 | 16/16 | 16/16 | 16/16 | 0.00828 | 0.01149 | 0.00789 |
| +0.075 | 15/16 | 16/16 | 16/16 | 0.05105 | 0.03033 | 0.03263 |
| -0.075 | 15/16 | 16/16 | 16/16 | 0.06903 | 0.04083 | 0.03840 |
| +0.150 | 13/16 | 16/16 | 16/16 | 0.08509 | 0.04121 | 0.04474 |
| -0.150 | 14/16 | 16/16 | 16/16 | 0.09153 | 0.06211 | 0.04923 |
| +0.300 | 11/16 | 12/16 | 15/16 | 0.14584 | 0.09961 | 0.09872 |
| -0.300 | 13/16 | 16/16 | 16/16 | 0.13972 | 0.09414 | 0.07003 |
| switch | 15/16 | 16/16 | 16/16 | 0.05966 | 0.04171 | 0.03380 |

### Playback

From the repository root, the duty-0.55 policy is:

```bash
.venv/bin/python experiments/mujoco-rl/play.py experiments/mujoco-rl/runs/trot-repeat-20261207/trot-4-duty055/latest.pkl
```

Replace `trot-4-duty055` with `trot-4-duty065`, `trot-4-duty060`,
`trot-4-dr-mild`, or `trot-4-dr-aggressive` for the other policies.
Add `--randomized --domain-seed 20001` to use a DR policy’s saved profile.
For a paired stress test of any policy, also pass `--domain-profile aggressive`.
W/S adjust speed, Space stops, R resets, and Esc closes the viewer.

![comparison](runs/trot-repeat-20261207/comparison.png)

![robustness](runs/trot-repeat-20261207/robustness.png)

Artifact checks: [validation.json](runs/trot-repeat-20261207/validation.json).
