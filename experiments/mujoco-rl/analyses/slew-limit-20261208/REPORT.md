# Simulation with a 15 rad/s joint-command slew limit

2026-12-08

Tested the original seed-0 duty-0.60 trot-4 baseline and both final DR policies. The limit is 0.3 rad per hip per 20 ms control update, including the first command from zero. It is applied after action scaling/joint-limit clipping, before randomized actuator delay. No retraining was performed.

Each policy ran the original eight command cases: stand, ±0.075, ±0.15, ±0.30 m/s, and stop/forward/stop/reverse/stop, for up to 20 seconds each. Nominal tests use the fixed settled reset. Mild and aggressive conditions use the same seeds 20001–20016 and the same physical parameters/noise/disturbance initialization as the original evaluations. This is 792 new limited trials compared with 792 saved unlimited trials.

The observed degradation is small on average: nominal moving-speed RMSE improves 0.48% for the baseline and worsens 1.16% for mild DR and 3.46% for aggressive DR. All three retain 8/8 nominal survival. Across the randomized tests, there are **no new falls and four recovered failures**. Shared-survivor moving RMSE changes range from −0.19% to +2.14%. Aggressive DR now completes all 128 aggressive-domain trials, versus 127 originally; mild DR still has four failures there, and the baseline has fourteen.

Individual commands can be more affected than the averages suggest. For aggressive DR at nominal −0.30 m/s, RMSE rises from 0.03254 to 0.03850 m/s (18.3%). Nominal standing and command-switching trajectories remain unchanged for all three policies. Whole-pattern gait-match averages shift by less than 0.6 percentage points in every policy/condition combination. The limit clips only 0.0125–0.1594% of hip updates across the nine combinations, so most commands pass through unchanged.

## Forward tracking and survival

Arrows show **original unlimited → 15 rad/s limited**. Moving RMSE is the arithmetic mean of each trial’s forward-speed RMSE over the six fixed nonzero commands. This table includes shortened trials that fell; see the shared-survivor table below to remove that duration difference.

| Conditions | Policy | Survival | Moving vx RMSE (m/s) | Change |
| --- | --- | ---: | ---: | ---: |
| Nominal | Original duty-0.60 baseline | 8/8 → 8/8 | 0.02622 → 0.02609 | -0.48% |
| Nominal | Mild DR | 8/8 → 8/8 | 0.02569 → 0.02598 | +1.16% |
| Nominal | Aggressive DR | 8/8 → 8/8 | 0.02763 → 0.02859 | +3.46% |
| Mild | Original duty-0.60 baseline | 123/128 → 124/128 | 0.05652 → 0.05617 | -0.62% |
| Mild | Mild DR | 128/128 → 128/128 | 0.03084 → 0.03144 | +1.98% |
| Mild | Aggressive DR | 128/128 → 128/128 | 0.03555 → 0.03580 | +0.70% |
| Aggressive | Original duty-0.60 baseline | 112/128 → 114/128 | 0.09704 → 0.09477 | -2.34% |
| Aggressive | Mild DR | 124/128 → 124/128 | 0.06137 → 0.06167 | +0.48% |
| Aggressive | Aggressive DR | 127/128 → 128/128 | 0.05562 → 0.05582 | +0.34% |

## Tracking on shared survivors

Only moving-command trials completed for 20 seconds by both versions are included.

| Conditions | Policy | Paired trials | Moving vx RMSE (m/s) | Change |
| --- | --- | ---: | ---: | ---: |
| Mild | Original duty-0.60 baseline | 91 | 0.05094 → 0.05107 | +0.25% |
| Mild | Mild DR | 96 | 0.03084 → 0.03144 | +1.98% |
| Mild | Aggressive DR | 96 | 0.03555 → 0.03580 | +0.70% |
| Aggressive | Original duty-0.60 baseline | 81 | 0.07692 → 0.07677 | -0.19% |
| Aggressive | Mild DR | 92 | 0.05683 → 0.05708 | +0.44% |
| Aggressive | Aggressive DR | 95 | 0.05326 → 0.05440 | +2.14% |

## Gait, yaw and limiter activity

Gait and yaw averages use all moving-command trials, including shortened failures. Whole-pattern match means all four measured contacts agree with the desired clock. Limited-update fraction includes all commands and startup, pooled across hips.

| Conditions | Policy | Whole-pattern match (%) | Yaw RMS (rad/s) | Hip updates clipped (%) |
| --- | --- | ---: | ---: | ---: |
| Nominal | Original duty-0.60 baseline | 54.82 → 55.10 | 0.07840 → 0.07794 | 0.0125 |
| Nominal | Mild DR | 61.05 → 60.70 | 0.06548 → 0.06658 | 0.0687 |
| Nominal | Aggressive DR | 50.68 → 50.98 | 0.08842 → 0.08729 | 0.1594 |
| Mild | Original duty-0.60 baseline | 45.47 → 46.06 | 0.11265 → 0.10733 | 0.0243 |
| Mild | Mild DR | 56.10 → 56.18 | 0.07684 → 0.07635 | 0.0920 |
| Mild | Aggressive DR | 48.98 → 49.00 | 0.09698 → 0.09742 | 0.1262 |
| Aggressive | Original duty-0.60 baseline | 34.60 → 35.01 | 0.18479 → 0.17785 | 0.0796 |
| Aggressive | Mild DR | 43.15 → 43.05 | 0.12107 → 0.12000 | 0.0792 |
| Aggressive | Aggressive DR | 42.84 → 42.94 | 0.12197 → 0.12127 | 0.1096 |

## Individual survival changes

**Original duty-0.60 baseline, mild conditions:** 0 new falls, 1 recovered failure.

- `20002/-0.150`: unlimited fall at 1.20 s; limited completed 20 s.

**Mild DR, mild conditions:** 0 new falls, 0 recovered failures.

**Aggressive DR, mild conditions:** 0 new falls, 0 recovered failures.

**Original duty-0.60 baseline, aggressive conditions:** 0 new falls, 2 recovered failures.

- `20010/-0.150`: unlimited fall at 7.16 s; limited completed 20 s.
- `20010/-0.300`: unlimited fall at 14.90 s; limited completed 20 s.

**Mild DR, aggressive conditions:** 0 new falls, 0 recovered failures.

**Aggressive DR, aggressive conditions:** 0 new falls, 1 recovered failure.

- `20009/+0.300`: unlimited fall at 13.14 s; limited completed 20 s.

## Validation and reproduction

All 792 trials stayed within 15 rad/s, including startup (floating-point tolerance 1e-10 rad/s). All 24 nominal trials passed raw ONNX/JAX target parity before the external limiter; maximum discrepancy 3.95e-07 rad. All 495 trials with no clipped commands reproduced every original result field exactly. An explicitly unlimited replay also reproduced every prior result field for the baseline’s 20-second −0.3 m/s trial. Independent captured-target checks verified the scalar clipping rule, previous limited target, startup, clipping counts and measured slew. Both CLIs reject zero, negative and nonfinite limits.

The actual interactive GLFW viewer passed a one-second smoke run. Event-loop checks verified the overlay and identical command traces after R/reset and L/reload, both nominally and in an aggressive domain. Python compilation and whitespace checks passed. Checkpoint, ONNX, original evaluation and model XML hashes are preserved.

The full metric comparison, original/result hashes, source hashes and all nine evaluation commands are in [summary.json](summary.json). [trials.json](trials.json) retains per-trial before/after tracking, survival, contacts and torque, plus applied slew and limiter activity. Full evaluator outputs/logs remain local under `raw/`.

To reproduce a single nominal evaluation, choose an unused output filename:

```bash
.venv/bin/python experiments/mujoco-rl/evaluate.py \
  experiments/mujoco-rl/runs/gaits-20261206/trot-4/latest.pkl \
  --onnx experiments/mujoco-rl/runs/gaits-20261206/trot-4/actor.onnx \
  --slew-rate 15 --seconds 20 --output /tmp/trot-slew15-new.json
```

For randomized tests, replace `--onnx ...` with `--randomized --domain-profile mild --seeds 16 --seed-start 20001` (or `--domain-profile aggressive`). Viewer commands and controls are in [the experiment README](../../README.md#keyboard-inference).

These are finite deterministic simulation comparisons under the existing model and prescribed randomization distributions; they do not estimate hardware reliability. The cap constrains command increments rather than actual joint velocity.
