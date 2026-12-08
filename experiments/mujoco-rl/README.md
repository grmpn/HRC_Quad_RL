# Hip-only walking with MJX and Brax PPO

This experiment trains four hip position targets on the tracked
`../mujoco-gait/scene-hardware.xml` by default. Knees remain passive with their
original spatial spring tendons, servo gains are 30/1, and hip torque limits
are ±10 N m. Historical checkpoints continue to use `scene.xml`.

## Phase-aware gait experiments

The [master experiment summary](EXPERIMENT_SUMMARY.md) reports average forward
velocity, yaw rate, tracking error, and each foot's contact percentage per command.
It updates automatically after every run; unfinished results remain pending.

The 2026-12-06 suite is complete: seven fresh nominal policies, each with
15,052,800 transitions and eight successful 20-second native tests. **Trot-4 is
the recommended starting point for future domain randomization**, with mean
moving-command forward RMSE 0.0262 m/s and full contact-pattern match 54.8%.
Contact timing remains imperfect; survival does not establish a clean gait.

Final checkpoints, ONNX exports, configurations, metrics, native results, logs,
plots, and provenance checks are versioned under `runs/gaits-20261206/`.
Periodic intermediate checkpoints and exploratory evaluations remain local.
The report generator includes the reviewed `findings.md` in that suite directory,
so rebuilding the tables also retains the recommendation and timing caveat.

Generate a visual comparison from the saved final evaluations:

```bash
.venv/bin/python experiments/mujoco-rl/plot_gaits.py experiments/mujoco-rl/runs/gaits-20261206
```

This writes `comparison.png` and `comparison.svg` in the suite directory, with
measured velocities, signed yaw averages, and per-foot contact/stance percentages
at +0.15 m/s. Pending results stay blank and shortened trials carry a fall marker.
The historical references use the legacy physical model.
The accompanying `contact-phase.png`/`.svg` compares observed contact fractions
through the gait cycle with the desired stance schedule, also at +0.15 m/s.

`--no-imu --gait {trot,bound,pace,walk}` selects the new forward/backward task.
The actor receives five motor-feedback/command frames (65 values), followed by
the current global phase sine and cosine: **67 inputs**. The nominal critic has
**155 inputs**. The clock advances at the saved speed-dependent pendulum schedule
once per 20 ms control interval and resets on stop or episode reset. It is not
a measured contact phase. Playback, native evaluation, and the standalone ONNX
runtime use the same clock. The hardware model's free-swing estimate is 0.7693 Hz;
default cadence is about 1.154 Hz at 0.15 m/s and 1.539 Hz at 0.30 m/s.

Leg order is **1 rear right, 2 front right, 3 front left, 4 rear left**.
Desired stance is `(phase + offset) % 1 < duty_factor`; stopping requires all
four feet in contact.

| Gait | Phase offsets, legs 1–4 | Default stance fraction | Shared command groups |
| --- | --- | --- | --- |
| Trot | 0, .5, 0, .5 | .60 | 1/3 and 2/4 |
| Bound | 0, .5, .5, 0 | .60 | 1/4 and 2/3 |
| Pace | 0, 0, .5, .5 | .60 | 1/2 and 3/4 |
| Walk | 0, .75, .25, .5 | .75 | Four independent commands |

Walk swings one foot at a time in cyclic order 1, 2, 4, 3. Override offsets with
`--gait-phase-offsets P1 P2 P3 P4` and stance duration with `--gait-duty-factor`.
Offsets must be in [0, 1). `--symmetric-actions` makes the actor emit two values
for trot, bound, or pace. Commands expand to the listed pairs, with joint-axis
signs `[+1, -1, +1, +1]` so equal commands mean equal physical swing directions.
Four-action variants retain independent joint commands. Shared pairs must have
equal phases; walk rejects this option. Action-rate regularization uses the four
expanded commands in both modes, keeping its physical scale consistent.

The new reward keeps the existing stability, effort, swing-velocity, swing-force,
slip, and overload terms, with these changes (all multiplied by control dt):

| Term | Weight and definition |
| --- | --- |
| Forward tracking | +1.5 × exp(-(COM vx − command)² / .04) |
| Lateral velocity | −5 × COM vy² |
| Yaw rate | −.5 × gyro z² |
| Whole contact schedule | +1 × mean of each foot's stance/swing match |

There is no zero-yaw tracking reward or lateral component in the forward tracking
reward. For contact tracking, `loaded = 1 - exp(-(force / 2 N)²)`. Each stance foot
earns `loaded`; each swing foot earns `1 - loaded`. Missing any stance foot reduces
the reward even when the other feet are loaded. This is a soft incentive, not a
guarantee of the requested footfalls. Native evaluation measures per-foot stance
contact recall, swing air recall, and the fraction of frames matching all four
desired contacts, using a >1 N contact threshold.

Run the full seven-policy comparison in a **new** directory:

```bash
.venv/bin/python experiments/mujoco-rl/run_gaits.py \
  --output experiments/mujoco-rl/runs/gaits-20261206
```

The runner serially trains trot/bound/pace/walk with four actions and then
trot/bound/pace with two actions. Each starts from scratch with seed 0, requests
15M transitions, uses 512 environments, 2 ms feet-only physics, 128/128/128 actor
and critic networks, and disables domain randomization. PPO rounds each budget
up to full batches. Every run retains periodic checkpoints, configuration, reward
weights and metrics, then exports ONNX and executes eight 20-second native command
tests with ONNX parity. `suite.json` records completion and comparison metrics;
per-run logs live alongside the run folders. An error stops the suite, and existing
directories are never overwritten. `--experiments` can select named runs such as
`trot-4 walk-4`; use a new parent directory for any subsequent experiment.

For one policy, the equivalent command is:

```bash
XLA_FLAGS=--xla_gpu_autotune_level=0 .venv/bin/python experiments/mujoco-rl/train.py \
  --no-imu --gait trot --feet-only --simulation-dt .002 \
  --num-envs 512 --batch-size 128 --critic-width 128 \
  --steps 15000000 --evals 16 --eval-envs 32 \
  --output experiments/mujoco-rl/runs/trot-phase-new
```

Checkpoint format 7 saves the gait, custom offsets, and action sharing. Formats
2–6 preserve their original observations, rewards, actions, and physics.
`--resume` restores the saved gait and network shape; to branch into a DR
experiment, pass a chosen new checkpoint plus `--domain-randomization` and a new
output path. The noisy actor retains its clock and the critic gains domain inputs.
No IMU or contact sensing is added to the actor. For ONNX, supply 67 raw inputs
including the clock, or use `MotorPolicy`, which maintains the clock internally
and resets it with sensor history. Two-action ONNX models expose a two-value
`action` output and a four-value `hip_targets` output.

## Trot duty-factor and randomization repeat: 2026-12-07

The separate [trot experiment summary](TROT_EXPERIMENT_SUMMARY.md) tracks three
fresh four-action trot runs (duty .55, .65, .60; seed 1; 15M steps each), followed
by independent mild/aggressive DR branches from the original seed-0 trot-4
checkpoint (15M additional steps each). The old gait summary remains unchanged.

```bash
# Requires a new, nonexistent output directory:
.venv/bin/python experiments/mujoco-rl/run_trot.py \
  --output experiments/mujoco-rl/runs/trot-repeat-20261207
```

`--domain-profile mild` retains every previous distribution. `aggressive` expands
sliding friction to 0.3–1.5, per-hip encoder zero offsets to ±3°, total additional
latency to 16 ms, and the mass, COM, gain, damping, sensing, pose, and disturbance
ranges documented in the separate summary. Zero offsets affect both observations
and servo error and stay fixed within an episode. Springs and joint limits are
unchanged. Profiles use the same 61 privileged physical/calibration parameters.

Checkpoint format 8 saves the selected profile and validates its full ranges;
formats 2–7 retain the historical mild profile. Randomized playback defaults to
the checkpoint profile. To compare any motor-only policy under the same conditions:

```bash
.venv/bin/python experiments/mujoco-rl/evaluate.py PATH/latest.pkl \
  --randomized --domain-profile aggressive --seeds 16 --seed-start 20001 \
  --seconds 20 --output NEW-EVALUATION.json
```

Both DR policies and the original reference are tested on both profiles with
identical held-out seeds, plus nominal ONNX parity tests for every new policy.
The summary distinguishes survival and tracking, includes comparisons restricted
to trials both policies completed, and reports contact timing separately.

## Hardware mass and feet update: 2026-12-06

The new `hardware` model uses **3.7 kg excluding balls + 0.2 kg for four balls =
3.9 kg total**. This adopts the approximate 30% infill estimate, not measured
component masses. Existing link masses and COM inertias are multiplied by
`3.7 / 4.045104`, retaining their relative distribution and COM positions.
Each 50 g ball is then merged into its shin with the new combined COM,
solid-sphere inertia `2*m*r²/5`, and parallel-axis terms. The resulting base,
individual thigh, and individual shin-plus-ball masses are 3.326530,
0.047864, and 0.095504 kg, respectively.

The balls have the confirmed **1.75 in / 44.45 mm diameter**. The converter
inserts each ball upward along the shin's local +y axis until the sphere first
touches the actual CAD cup triangles. Their centers move downward by
12.456–12.469 mm from the old 40 mm-ball placement; small differences come from
the exported mesh coordinates. Visuals and collision spheres use the same
position and radius. Balls remain rigidly attached to the shins; polyurethane
is represented as a solid mass, without a deformable material model.
Friction (0.9 sliding) and contact compliance remain provisional inherited
values. Springs, joint limits, armature, damping, and motor gains are unchanged.

```bash
# Reproduce the updated XML; leaves historical scene.xml/quadruped.xml intact:
.venv/bin/python experiments/mujoco-gait/convert.py
# Zero-target PD measurement, then interactive review:
.venv/bin/python experiments/mujoco-rl/stand.py --view
# Save a fresh report for the feet-only training configuration:
.venv/bin/python experiments/mujoco-rl/stand.py --feet-only --output /tmp/standing.json
```

The viewer shows live signed hip torques. Drag to orbit, scroll to zoom,
Space to pause, R to restart, and Esc to close. No trained policy is used.
`stand.py` refuses to overwrite an existing report.

The 20-second native MuJoCo test used zero position/velocity targets,
`tau = clip(-30*q - 1*dq, -10, 10)` N m, passive knees, 2 ms physics,
and a 20 mm initial foot clearance. Final-five-second means:

| Leg | Location | Signed hip torque (N m) | Peak magnitude over 20 s (N m) | Vertical foot load (N) |
| --- | --- | ---: | ---: | ---: |
| 1 | Rear right | -0.535875 | 1.338320 | 10.574622 |
| 2 | Front right | +0.418031 | 1.548034 | 8.553973 |
| 3 | Front left | -0.418640 | 1.548101 | 8.564702 |
| 4 | Rear left | -0.535345 | 1.338385 | 10.565703 |

Signs follow the URDF joint axes; values are output-side hip actuator torques.
All four feet stayed loaded throughout the measurement window. The robot
settled within 1.024° of the zero hip targets, with 0.065° body tilt and no
MuJoCo warnings. Maximum tilt over startup and standing was 0.228°. The
feet-only collision model produced identical results; repeating at 0.5 ms
changed the settled torque by less than 0.000001 N m. These are simulation
results under the approximate mass distribution and existing spring model.

Reports: [full collisions](standing/hardware-20261206.json),
[feet-only](standing/hardware-feet-only-20261206.json),
[0.5 ms](standing/hardware-dt0005-20261206.json).
Exact ball/CAD tangency and combined shin inertia were checked independently;
regeneration is byte-reproducible. A compiled ten-step CPU MJX smoke run was
finite. No training was performed for this update.

Fresh training uses `--model-variant hardware` by default; use
`--model-variant legacy` to reproduce the old model. Checkpoint format 6 saves
the model variant and hashes its scene/robot XML. Formats 2–5 explicitly load
the legacy model, whose XML bytes are preserved. **`--resume` restores the
checkpoint's model variant**, as it does the other physics settings. Resuming
an old policy therefore still uses its original physics. All completed training
results below refer to the legacy model.

## Fine-tuning with all domain randomizations

The accepted no-IMU baseline can be warm-started with the complete mild profile:

```bash
XLA_FLAGS=--xla_gpu_autotune_level=0 .venv/bin/python experiments/mujoco-rl/train.py \
  --resume experiments/mujoco-rl/runs/no-imu-forward-20261201/latest.pkl \
  --domain-randomization --domain-count 512 --domain-seed 1 \
  --num-envs 512 --batch-size 128 --learning-rate 0.0001 \
  --steps 15000000 --evals 16 --eval-envs 32 --seed 1 \
  --output experiments/mujoco-rl/runs/no-imu-dr-all-20261201
```

`--steps` adds transitions to the saved policy's count. This starts a new
optimizer and preserves the actor and existing critic weights/statistics.
`--domain-randomization` explicitly enables the new profile after restoring
the checkpoint's task configuration. Use a new output directory for every run.

All ranges below apply together, without a curriculum or a nominal-only subset.
Uniform physical parameters and calibration errors remain fixed within an episode:

| Property | Initial distribution |
| --- | --- |
| Mass and corresponding inertia | Torso ×U(0.9, 1.1); each leg link ×U(0.95, 1.05) |
| Torso COM displacement | ±5 mm x/y; ±3 mm z |
| Effective foot/floor sliding friction | U(0.6, 1.2), applied to both contacting geoms |
| Per-motor position and damping gains | Each ×U(0.9, 1.1) |
| Per-motor torque limit | Original ±10 N m ×U(0.9, 1.0) |
| Joint viscous damping | Each ×U(0.8, 1.2) |
| Hip reflected armature | Each ×U(0.9, 1.1) |
| Additional drivetrain friction | Hip U(0.01, 0.05) N m; knee U(0.002, 0.01) N m |
| Contact compliance | Contact time constant ×U(0.8, 1.2); damping ratio ×U(0.9, 1.1) |
| Floor roll and pitch | Each ±2° |
| Encoder zero offsets | Each hip ±0.01 rad; affects reported position and servo error |
| Torque measurement | Offset ±0.2 N m; scale ×U(0.95, 1.05) |
| Fresh measurement noise | Gaussian σ = 0.003 rad, 0.05 rad/s, 0.1 N m for q/dq/torque |
| Combined additional latency | Uniform 0–10 ms in physics-step increments, split between action and observation |
| Initial pose | Hip offsets ±0.02 rad; base roll/pitch offsets ±2° about the torso COM |
| External pushes | Horizontal 1–3 N, random direction, 0.1 s duration, every 3–6 s |

Spring stiffness, damping, and rest length stay unchanged. Joint ranges and the
actor's action mapping are preserved. Drivetrain friction is a smooth Coulomb
approximation `-F*tanh(dq/0.1)` applied at each physics substep. Contact forces
use the actual sampled friction; reducing only floor friction would otherwise
be masked by MuJoCo's combination with the foot coefficient.

`randomization.py` creates a reproducible finite pool of 512 physical models.
Each model gets native `mj_setConst` recomputation of derived mass/inertia solver
constants and a settled pose. Every episode samples a model index afresh, then
samples new pose offsets, latency, noise, and pushes. Initial feet are lifted
out of penetration after pose perturbation. The default GPU evaluation uses a
separate 64-model pool with seed `domain_seed + 10000`. The exact model pools
are saved as `training-domains.npz` and `evaluation-domains.npz`.

The actor remains **65 inputs**, with no IMU or privileged additions. Noise is
sampled once for each arriving measurement and retained as it moves through
history. Delayed measurements are taken at actual physics substeps; delayed
actions hold the previous target until their sampled arrival time. The total
additional delay never exceeds 10 ms. The critic receives clean history and
ground truth, plus 61 normalized domain parameters, two delays, push force and
push timing: **221 inputs**. Its additional input weights start at zero, preserving
the original learned value function; new normalizer entries start at zero mean
and unit standard deviation. Actor weights/statistics are restored exactly.

Rewards and the nominal pendulum frequency are retained. Height reward and fall
detection use distance above the sloping floor. Checkpoint format 5 saves and
checks the profile version/ranges; formats 2–4 still load with their original
observations and fixed physics. ONNX export keeps the same 65-input deployment
contract; simulation randomizations are not embedded in the ONNX model.

Native evaluation samples fresh domains independently of the training pool.
Use identical seeds for paired baseline/fine-tuned comparisons:

```bash
.venv/bin/python experiments/mujoco-rl/evaluate.py \
  experiments/mujoco-rl/runs/no-imu-dr-all-20261201/latest.pkl \
  --randomized --seeds 16 --seed-start 20001 --seconds 20 \
  --output experiments/mujoco-rl/runs/no-imu-dr-all-20261201/randomized-eval.json
# Interactive playback with all randomizations; R reproduces the same trial:
.venv/bin/python experiments/mujoco-rl/play.py \
  experiments/mujoco-rl/runs/no-imu-dr-all-20261201/latest.pkl \
  --randomized --domain-seed 20001
```

Omit `--randomized` for nominal native playback/evaluation, including when a
checkpoint was trained with domain randomization. ONNX export and optional
rollout parity use the commands in the next section with the new run path.

### Completed randomized fine-tune: 2026-12-01

`runs/no-imu-dr-all-20261201` started from the accepted 15,052,800-step baseline
and completed **15,052,800 additional transitions**, for **30,105,600 total**.
All randomizations above were enabled together, including initial pose offsets.
PPO took **1,796.96 s / 29.95 min**, excluding physical-model pool preparation,
with seed 1 and learning rate 1e-4. Final held-out GPU return was 20.0732 and mean
episode length 500/500. All 16 metric records and final parameters were finite;
15 periodic checkpoints were retained, and the original baseline is unchanged.

Paired native MuJoCo evaluation used **16 fresh physical domains × eight command
cases × 20 seconds**, seeds 20001–20016, with identical perturbation seeds for
both policies. Survival improved from **113/128 to 128/128**; all 15 previous
failures completed after fine-tuning, with no regressions in survival.

| Forward command (m/s) | Baseline completed /16 | Fine-tuned completed /16 | Baseline forward RMSE | Fine-tuned forward RMSE |
| --- | --- | --- | --- | --- |
| 0 | 15 | 16 | 0.01618 | 0.00540 |
| +0.075 | 15 | 16 | 0.07197 | 0.03318 |
| -0.075 | 14 | 16 | 0.07734 | 0.02942 |
| +0.150 | 16 | 16 | 0.08497 | 0.03248 |
| -0.150 | 13 | 16 | 0.09974 | 0.03272 |
| +0.300 | 16 | 16 | 0.09748 | 0.05292 |
| -0.300 | 10 | 16 | 0.11578 | 0.06144 |
| Stop/forward/stop/reverse/stop | 14 | 16 | 0.06009 | 0.02537 |

RMSE entries are means of per-trial forward RMSE in m/s, measured until fall or
timeout. Across all trials, this decreased from **0.07794 to 0.03411 m/s** (56.2%).
Restricting to the 113 trials both policies completed avoids unequal-duration
comparison: **0.06660 to 0.03351 m/s** (49.7%). This is evidence for improvement
within these sampled distributions, not a hardware test or a broader terrain test.

All eight nominal 20-second native tests survived. Mean forward speed for
commands +0.075/-0.075 was +0.05964/-0.06546 m/s; for +0.15/-0.15 it was
+0.15891/-0.15779; and for +0.30/-0.30 it was +0.29676/-0.28936. Low-speed
reverse improved from the baseline's -0.00401 m/s. These tests measure tracking
and survival, not whether the intended diagonal cadence has been established.

The final actor was exported to `actor.onnx` with `actor.json` documenting the
unchanged motor-feedback interface and the training randomization profile.
Graph checks and batch-1/batch-64 JAX parity passed (max action error 4.17e-7).
ONNX target parity also passed across all 136 native rollouts (max error
3.13e-7 rad), including noisy and delayed inputs. The run contains
`baseline-randomized.json`, `randomized-eval.json`, `nominal-eval.json`,
`summary.json`, `comparison.png`/`.svg`, and the report-generation script.
Native and MJX contact trajectories can diverge numerically; native performance
was evaluated separately rather than inferred from GPU return.
Training implementation: `17ebd88`. Run artifacts remain local and gitignored.

## No-IMU forward/backward policy

Train a **fresh** motor-feedback policy, with no domain randomization:

```bash
XLA_FLAGS=--xla_gpu_autotune_level=0 .venv/bin/python experiments/mujoco-rl/train.py \
  --no-imu --feet-only --simulation-dt 0.002 --num-envs 512 --batch-size 128 \
  --critic-width 256 --steps 15000000 --evals 16 --seed 0 \
  --output experiments/mujoco-rl/runs/no-imu-forward-20261201
```

Choose a new output directory for subsequent runs. `--no-imu` restricts commands
to forward/backward (±0.3 m/s by default); lateral and yaw targets are zero.
Physics, starting pose, and feedback are fixed. Sampling commands and PPO actions
is task/exploration sampling. Domain randomization is deferred to a later stage.

The actor has **65 inputs**: five frames, newest first, of:

| Frame indices | Input |
| --- | --- |
| 0:4 | Hip output-side joint positions, rad, legs 1–4 |
| 4:8 | Hip output-side joint velocities, rad/s, legs 1–4 |
| 8:12 | Applied motor torque feedback, N m, legs 1–4 |
| 12 | Desired forward velocity, m/s; negative means reverse |

Only the four powered hips are observed. Passive knee encoders, IMU, base state,
contact sensors, previous actions, and gait phase are excluded. The 50 Hz history
spans 80 ms between oldest and newest samples; fill all frames with the first
measurement on reset. Torque is MuJoCo's clipped actuator torque after forwarding
the current state, used as the idealized motor feedback in this initial run.

The critic has **153 inputs**: the actor history plus height/quaternion/all joint
positions, all generalized velocities and accelerations, gyro, accelerometer,
whole-robot COM velocity in the nose frame, projected gravity, relative foot
positions, average foot velocities over the last control interval, foot contact
forces, sine/cosine of gait phase, scheduled frequency, and previous action.
IMU and ground truth remain available to rewards, evaluation, and the critic.
COM velocity is the mass-weighted whole-robot subtree velocity, distinct from
the IMU-site velocity used by the historical task.

`gait.py` treats each stiff-knee leg as a rigid physical pendulum around the hip:
`f0 = sqrt(m*g*r/I_hip)/(2*pi)`. Limb masses, COMs, inertia tensors, parallel-axis
terms, and reflected hip armature come from the settled model. This gives
**0.64745 Hz**. A point-mass estimate using the 0.2471 m hip-to-foot length would
give 1.003 Hz; the physical estimate accounts for the model's substantial
0.0045 kg m² armature. This is an initial free-swing estimate, not the natural
frequency of the closed-loop servo or an identified hardware resonance. The
spring remains at its original stiffness; spring compression does not set cadence.

The requested frequency is `min(f0*(1 + scale*abs(vx)/forward_limit), 2 Hz)`,
with default scale 1: 0.971 Hz at 0.15 m/s and 1.295 Hz at 0.30 m/s. Stop commands
(|vx| ≤ 0.01) stop/reset the reward clock. Diagonal pairs 1/3 and 2/4 differ by
half a cycle; each leg has 60% stance. Smooth `sin²` swing weights fade in with
speed up to 0.05 m/s. `--gait-speed-scale`, `--gait-max-frequency`, and
`--gait-duty-factor` are checkpointed. The actor receives no clock input.

The original rewards below remain, with planar tracking sharpened from denominator
0.25 to 0.04 (m/s)² and based on COM velocity. Added terms, each multiplied by dt:

| Term | Weight and definition |
| --- | --- |
| Swing velocity | +0.6 × mean swing-weighted exp(-(relative foot vx − target)² / 0.15²) |
| Swing contact force | -0.4 × mean swing-weighted (1 − exp(-(force/F0)²)) |
| Stance slip | -0.1 × mean (1 − swing weight) × (1 − exp(-horizontal foot speed²/0.01)) |
| Contact overload | -0.1 × mean max(force/F0 − 2, 0)² |

`F0 = total_mass*g/2` (about 19.84 N). Contact forces are decoded solver force
magnitudes, summed per foot against the floor at each control endpoint. The
body-relative swing target is `vx*duty/(1-duty)*(pi/2)*sin(pi*swing_phase)`;
its integral balances stance displacement. Foot velocity uses the endpoint
displacement over 20 ms in nose axes, subtracting COM forward velocity for the
swing reward. These soft rewards encourage gait timing; measure realized motion
and contact fractions before claiming that the policy follows the clock.

Checkpoint format 4 stores this observation contract. Formats 2/3 retain their
original IMU actor and task on loading; an IMU checkpoint cannot warm-start this
new observation shape. `--resume` always restores the checkpoint's full task.

### ONNX export and native evaluation

```bash
uv pip install --python .venv/bin/python -r experiments/mujoco-rl/requirements-onnx.txt
.venv/bin/python experiments/mujoco-rl/export_onnx.py \
  experiments/mujoco-rl/runs/no-imu-forward-20261201/latest.pkl \
  --output experiments/mujoco-rl/runs/no-imu-forward-20261201/actor.onnx
.venv/bin/python experiments/mujoco-rl/evaluate.py \
  experiments/mujoco-rl/runs/no-imu-forward-20261201/latest.pkl \
  --onnx experiments/mujoco-rl/runs/no-imu-forward-20261201/actor.onnx \
  --seconds 20 --output experiments/mujoco-rl/runs/no-imu-forward-20261201/native-eval.json
```

The exporter writes an ONNX model and JSON contract, refuses existing outputs,
checks the graph, and verifies batch-1/batch-64 numerical parity with JAX. The
input is raw float32 `[batch, 65]`; normalization, ELU layers, deterministic tanh
action, scaling, and joint-limit clamping are included. Outputs are `action`
(`[batch, 4]`, normalized) and `hip_targets` (`[batch, 4]`, radians). It exports
only the actor and its statistics. The evaluator checks stationary, ±0.075,
±0.15, ±0.3 m/s and command switching, including ONNX parity on actual rollouts.
It reports survival, tracking, contact fractions/forces, torque peaks, and the
dominant hip-motion frequency (an FFT diagnostic, not a footfall measurement).
It also reports per-hip mean, population standard deviation, peak, and
99th-percentile target slew as
`abs(target[t] - target[t-1]) / control_dt`, with the initial jump from the
reset's zero target listed separately. Counts above 2 rad/s help compare with
the ROS target limiter; these are command changes, not motor velocities.
`peak_hip_velocity_rad_s` samples actual hip velocity at control endpoints only.
The [2026-12-08 slew analysis](analyses/slew-20261208/summary.json) compares the
original duty-0.60 baseline and both final DR policies across nominal, mild,
and aggressive conditions; [per-trial measurements](analyses/slew-20261208/trials.json)
retain startup, peak events, and percentile measurements. Observed maxima are
finite-test estimates; the ±0.5 rad output range gives a conservative 50 rad/s
bound on consecutive 20 ms target differences.
The [pooled slew statistics](analyses/slew-20261208/statistics.json) give mean
and population standard deviation across all hip updates, including startup,
with separate moving-command and per-command results.

`onnx_policy.MotorPolicy` maintains history and returns targets using only NumPy
and ONNX Runtime. Call it once per 20 ms with four `position`, `velocity`, and
`torque` values plus scalar `forward`; call `reset()` on episode/controller reset.
The CLI accepts those fields as JSON lines on stdin and emits `hip_targets_rad`.
No simulator, JAX, critic, or motor communication is required by this runtime.

For GO-M8010-6, Unitree's SDK exposes q/dq/tau feedback. Supply **output-side**
values with calibrated zeros and the model's joint signs; do not feed raw rotor
units into the policy. The documented gear ratio is 6.33: rotor position/speed
divide by the ratio and ideal torque multiplies by it. Verify the exact SDK/API
convention before applying conversion; don't convert twice. Match output-side
PD gains 30 N m/rad and 1 N m s/rad and the simulated ±10 N m torque limit.
The motor's published peak torque is not a reason to raise this run's limits.
Real feedback bias, gearing losses, timing, and hardware limits remain to be
addressed before deployment; this run is simulation validation.
See the [manufacturer SDK](https://github.com/unitreerobotics/unitree_actuator_sdk)
and [Unitree motor manual](https://techshare.co.jp/faq/wp-content/uploads/2023/12/GO-M8010-6_Motor_User_Manual_V1.0.pdf).

### Completed run: 2026-12-01

`runs/no-imu-forward-20261201` completed **15,052,800 transitions** (15M requested,
rounded to PPO batches) in **1,577.37 s / 26.29 min**, seed 0, without domain
randomization. Final Brax evaluation return was 19.8974 and mean episode length
500/500. All 16 metric records and checkpoint parameters were finite; 15 periodic
checkpoints were retained, with `latest.pkl` identical to the final checkpoint.

Final native MuJoCo tests, each starting from the fixed settled state:

| Forward command (m/s) | Mean forward speed (m/s) | Forward RMSE (m/s) | Survived |
| --- | --- | --- | --- |
| 0 | -0.00001 | 0.00470 | 20 s |
| +0.075 | +0.03886 | 0.05042 | 20 s |
| -0.075 | -0.00401 | 0.07274 | 20 s |
| +0.150 | +0.15252 | 0.03444 | 20 s |
| -0.150 | -0.12184 | 0.04646 | 20 s |
| +0.300 | +0.29803 | 0.02768 | 20 s |
| -0.300 | -0.27764 | 0.05026 | 20 s |

A continuous 20-second stop/forward/stop/reverse/stop test also survived, with
forward RMSE 0.02859 m/s. These are eight deterministic tests, not a robustness
estimate. **Low-speed reverse and the desired gait remain unresolved.** During
motion, leg 4 was mostly unloaded (0–9.5% contact above 1 N), while the other legs
carried the robot. Dominant hip-motion frequencies included 2.6–16.1 Hz, above the
0.97–1.29 Hz reward clock. The soft gait rewards did not establish the intended
diagonal cadence. Speed tracking improved without IMU input, but this is not a
validated hardware gait. This policy was accepted as the baseline for the initial
domain-randomization experiment.

`actor.onnx` passed graph checks and JAX parity: maximum action error 2.98e-7 on
random batches and maximum target error 3.73e-7 rad across the eight native tests.
The run contains `actor.json`, `native-eval.json`, `summary.json`, and
`evaluation.png`/`.svg`. Implementation commit: `7b4b0ae`. Original XML and
historical checkpoints are preserved; the old policy's forward playback remains
numerically identical to its recorded result.

```bash
.venv/bin/python experiments/mujoco-rl/play.py \
  experiments/mujoco-rl/runs/no-imu-forward-20261201/latest.pkl
```

The remaining sections describe shared physics and the historical IMU baseline.

The six limb mesh assets use convex collision hulls reduced to 16 vertices via
MuJoCo's `maxhullvert`. Visual CAD meshes are unchanged, as are the spherical
feet and chassis collision box. Self-collisions remain enabled. This is an
approximation of limb surface contacts, applied identically in training and
playback; it does not change explicit link inertias. Use
`--collision-hull-vertices 0` to retain the original full hulls, or increase the
vertex budget. The shared source MJCF is never rewritten.

`--feet-only` enables only the four foot-sphere/floor collision pairs. Limb,
chassis, and robot self-collisions are disabled; CAD visuals and explicit mass
properties remain intact. This reduces MJX's candidate contacts from 186 to 4
and constraint rows from 752 to 24. It is a locomotion approximation: torso and
limbs can pass through other geometry, while the existing height/tilt fall
termination remains active. The collision mode is saved with each policy and
used in playback. Older checkpoints keep their original collision mode.

Newton solver and line-search iterations are capped at 8 each instead of the
source model's 100/50 caps. This bounds the cost of batched MJX solves. These
numerical settings, like the hull budget, are stored in each checkpoint and
used in native playback too. `--solver-iterations 100 --line-search-iterations 50`
restores the original caps. The physics timestep remains 0.5 ms by default.

## Setup

From the repository root, using Python 3.12:

```bash
uv pip install --python .venv/bin/python -r experiments/mujoco-rl/requirements.txt
# NVIDIA GPU support (omit on CPU-only machines):
uv pip install --python .venv/bin/python 'jax[cuda12]==0.8.2'
.venv/bin/python experiments/mujoco-gait/convert.py
```

The dependency file is tracked here because the root `pyproject.toml` and
`uv.lock` are local to this checkout. Re-running `uv sync` against that root
project can remove the RL dependencies; reinstall the requirements afterward.
Training uses the MJX JAX implementation, not Brax's older physics engines.
Keep the JAX/Flax pins: JAX 0.12 removes an API still used by Brax 0.14.2 PPO.
Compiled training programs are cached locally in `.jax_cache/`.
The first PPO/XLA compilation can take several minutes before the first
training progress line. Optional Warp-import notices can be ignored: this
experiment explicitly selects the MJX JAX backend.

## Train

```bash
.venv/bin/python experiments/mujoco-rl/train.py --output experiments/mujoco-rl/runs/baseline
```

For a faster run with feet-only contacts, a 2 ms physics step, 512 environments,
and three 128-wide layers in both networks:

```bash
.venv/bin/python experiments/mujoco-rl/train.py \
  --feet-only --simulation-dt 0.002 --num-envs 512 --batch-size 128 \
  --critic-width 128 --steps 15000000 --evals 16 \
  --output experiments/mujoco-rl/runs/feet-baseline
```

This uses 10 physics substeps per action instead of 40. Each PPO rollout batch
has 10,240 transitions; each minibatch has 2,560; each batch receives 16 optimizer
updates. The seed and remaining PPO coefficients are the defaults below.

Measured on the laptop RTX 3070 (steady PPO epochs, excluding compilation and
evaluation; the two feet-only tests each ran 40,960 transitions):

| Contacts | Physics step | Environments | Minibatch sequences | Critic | Transitions/s |
| --- | --- | --- | --- | --- | --- |
| Body, limbs, feet, self | 0.5 ms | 256 | 64 | 256/256/256 | 478–496 |
| Feet/floor only | 0.5 ms | 512 | 128 | 256/256/256 | 4,020–4,032 |
| Feet/floor only | 2 ms | 512 | 128 | 128/128/128 | 10,842–10,904 |

These are different complete configurations, not an isolated collision-only
speed ratio. At the last measured rate, 15 million transitions need roughly
23 minutes of steady training; compilation and evaluations add time. This is
an estimate from short tests, not a completed 15-million-step result. Native
2 ms random-action checks remained finite without numerical warnings. Existing
checkpoints still load with their original physics and architecture.

Defaults: 20 million control transitions, 256 parallel environments, 50 Hz
control, the original 0.5 ms physics step, 10-second episodes, four PPO epochs,
20-step unrolls, learning rate 3e-4, discount 0.99, GAE 0.95, PPO clip 0.2,
entropy coefficient 0.01, and gradient norm limit 1. Both networks use ELU;
the actor is 128/128/128 and the critic is 256/256/256. Brax maintains separate
running observation statistics for each input key. `--critic-width 128` reduces
the critic to 128/128/128; network sizes are stored in the checkpoint. The actor
uses a tanh Gaussian distribution during training and its deterministic mode
at inference.

Runs contain configuration/version records, JSONL metrics, periodic policy
checkpoints, and an atomically replaced `latest.pkl`. Run directories must be
new to avoid overwriting existing results. Checkpoints include actor, critic,
normalizer, task configuration, and a hash of the source MJCF. Load only trusted
checkpoints: they use Python pickle. Selected completed runs are versioned here.

```bash
# Disable lateral commands to first investigate forward walking and yaw:
.venv/bin/python experiments/mujoco-rl/train.py --lateral-limit 0
# Forward-only task:
.venv/bin/python experiments/mujoco-rl/train.py --lateral-limit 0 --yaw-limit 0
# Continue learning from a saved policy, with its original task configuration:
.venv/bin/python experiments/mujoco-rl/train.py --resume experiments/mujoco-rl/runs/baseline/latest.pkl
```

`--resume` restores the saved collision mode, timestep, network sizes, network
parameters, and observation statistics, but starts a fresh
optimizer and fresh episodes; it is a warm start, not an exact interrupted-run
resume. `--steps` specifies additional steps. PPO rounds training budgets up
to complete rollout batches. `--skip-eval` omits evaluation rollouts while
retaining checkpoint intervals. Use `--num-envs`, `--batch-size`, and
`--minibatches` to fit memory; their product/divisibility is checked.

## Historical IMU actor/critic boundary

Each actor frame has 29 entries, in this order:

| Entries | Measurement |
| --- | --- |
| 0:8 | All eight joint encoder positions, rad, hip/knee interleaved by leg |
| 8:16 | The eight corresponding joint velocities, rad/s |
| 16:19 | Raw site gyro, rad/s |
| 19:22 | Raw site accelerometer specific force, m/s², including gravity response |
| 22:25 | Current desired forward velocity, lateral velocity, yaw rate |
| 25:29 | Last commanded hip position targets, rad, legs 1–4 |

Five frames, newest first, form the 145-element actor input. There is no
quaternion, projected gravity, ground-truth linear velocity, global position,
contact state, gait phase, or terrain observation in the actor. Raw IMU means
MuJoCo `gyro` and `accelerometer` sensors, without attitude estimation or gravity
subtraction; Brax still normalizes network inputs. The noiseless IMU is attached
at the chassis inertial position, with +x toward the nose, +y left, +z up.
The history gives the feedforward actor a short temporal window.

The critic gets the actor vector plus projected gravity (3), IMU-site local
linear velocity (3), and site height (1): 152 entries total. Rewards may also
use simulation state. Playback calls the actor with **only** the actor key.
Episode resets clear history, previous action, command age, and command together
with physics, including when Brax automatically resets a fallen robot.

Actions are four normalized scalars. They map to hip targets around zero with
0.5 rad scale and are clamped to the source model's target limits. Existing
position servos produce the torques. There is no knee action.

## Historical commands and shared rewards

Commands are `[vx, vy, yaw_rate]` in the nose-forward frame: CAD **-x** is
forward, CAD **-y** is left, and +z yaw turns left. Default ranges are
±0.3 m/s forward, ±0.1 m/s lateral, and ±0.5 rad/s yaw. Commands are sampled
every three seconds, with 20% all-zero commands. This is task sampling, not
domain randomization. Physics, initial state, and sensors are deterministic;
there are no pushes, observation noise, randomized masses, gains, or friction.

All reward terms are multiplied by the 0.02 s control period:

| Term | Weight / definition |
| --- | --- |
| Planar velocity tracking | 1.5 exp(-squared planar error / 0.25) |
| Yaw tracking | 0.5 exp(-squared yaw error / 0.25) |
| Tilt | -1 × squared horizontal projected gravity |
| Vertical speed | -2 × squared local vertical speed |
| Roll/pitch rates | -0.05 × squared horizontal gyro |
| Height | -5 × squared departure from settled IMU height |
| Torque | -0.0002 × sum squared actuator torques |
| Joint speed | -0.0001 × sum squared joint speeds |
| Action change | -0.01 × squared change in normalized action |
| Joint limits | -1 × summed position-limit penetration |
| Standing still | -0.5 × squared pose error when command is zero |
| Alive | +0.2 |
| Falling | -5 on a terminating transition |

Episodes terminate below 0.14 m IMU height, beyond 60° tilt, or on nonfinite
physics. Timeouts are marked separately using Brax's episode wrapper. No fixed
trot phase, reference gait, or foot-airtime reward is imposed on the passive
knees. These are starting reward weights, not tuned hardware parameters.

All legs swing in sagittal planes. Yaw may emerge through differential
left/right strides and contact slip; direct lateral placement is unavailable.
At the settled pose, the foot Jacobians have lateral derivatives below
3e-6 m/rad, versus about 0.24 m/rad forward for the hips.
Sideways tracking is therefore an experiment, not a promised capability.
Assess each axis independently with `--command` and the reported velocity RMSE;
long survival or high aggregate reward alone does not demonstrate walking.

## Keyboard inference

```bash
.venv/bin/python experiments/mujoco-rl/play.py experiments/mujoco-rl/runs/baseline/latest.pkl
# Reproducible native-MuJoCo evaluation without a window:
.venv/bin/python experiments/mujoco-rl/play.py experiments/mujoco-rl/runs/baseline/latest.pkl \
  --headless --duration 10 --command 0.15 0 0
```

Focus the window. W/S increment forward/backward speed; A/D increment left/right
speed (0.05 m/s per press); Q/E increment left/right yaw (0.1 rad/s per press).
Holding a movement key repeats the increments. Commands latch and are clipped
to training ranges. **Space** sets all commands to zero; **P** pauses; **R** resets physics
and policy history; **L** reloads the checkpoint and resets (useful with a
training run's `latest.pkl`); **Esc** closes. The overlay shows commanded and measured
velocity. Falling pauses the window until reset. Headless playback instead ends
at a fall and reports elapsed simulation time, world displacement, mean measured
velocity, and velocity RMSE. `--speed` changes playback speed only.

`--slew-rate 15` limits each hip's commanded target change to **15 rad/s**, or
**0.3 rad per 20 ms control step**. The viewer displays the active limit. Omit
the option for unlimited targets. The limiter starts from zero on startup,
R (reset), and L (reload), and acts after action scaling/joint-limit clipping
and before randomized actuator delay. This limits target changes, not measured
joint velocity; playback `--speed` does not change the limit. The same option
is supported by `evaluate.py`, whose slew statistics measure the applied targets
and whose ONNX parity check compares the raw actor outputs before limiting.

```bash
# Original duty-0.60, seed-0 baseline:
.venv/bin/python experiments/mujoco-rl/play.py \
  experiments/mujoco-rl/runs/gaits-20261206/trot-4/latest.pkl --slew-rate 15
# Mild-domain-randomized policy:
.venv/bin/python experiments/mujoco-rl/play.py \
  experiments/mujoco-rl/runs/trot-repeat-20261207/trot-4-dr-mild/latest.pkl --slew-rate 15
# Aggressive-domain-randomized policy:
.venv/bin/python experiments/mujoco-rl/play.py \
  experiments/mujoco-rl/runs/trot-repeat-20261207/trot-4-dr-aggressive/latest.pkl --slew-rate 15
```

These commands use nominal physics. Add
`--randomized --domain-profile mild --domain-seed 20001` or
`--randomized --domain-profile aggressive --domain-seed 20001` to try a held-out
randomized domain with any policy. See the
[15 rad/s evaluation comparison](analyses/slew-limit-20261208/REPORT.md) for
nominal and paired randomized results against the original unlimited evaluations.

Playback uses a dedicated GLFW window with MuJoCo's native renderer so the
control keys do not also trigger MuJoCo Simulate shortcuts. Left-drag to orbit
the following camera and scroll to zoom. Standard Simulate option panels and
keyboard toggles are not present in this playback window.

The viewer uses native MuJoCo with the same model, time step, sensors, servo
mapping, and settled reset. The actor runs on CPU by default. MJX/native
numerical differences can still cause trajectory divergence and must be checked
before judging a training result.

Implementation references: [MJX API and feature support](https://mujoco.readthedocs.io/en/stable/mjx.html),
[Brax PPO](https://github.com/google/brax/tree/main/brax/training/agents/ppo).
