# Hip-only walking with MJX and Brax PPO

This experiment trains four hip position targets on the tracked
`../mujoco-gait/scene.xml`. Knees remain passive with their original spatial
spring tendons. Masses, inertias, joint ranges, spring parameters, friction,
servo gains (30/1), and 10 N m effort limits come from that model.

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
checkpoints: they use Python pickle. Artifacts are gitignored.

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

## Actor/critic boundary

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

## Commands and rewards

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
