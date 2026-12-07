# HRC_Quad_RL

[Master experiment summary](experiments/mujoco-rl/EXPERIMENT_SUMMARY.md): velocity
tracking, yaw averages, and per-foot contact percentages for the gait experiments.

[Trot repeat and randomization summary](experiments/mujoco-rl/TROT_EXPERIMENT_SUMMARY.md):
new duty-factor runs and mild/aggressive randomization comparisons.

## Environment setup

```bash
cd ~/dev/HRC_Quad_RL
uv venv --python 3.12
uv pip sync --python .venv/bin/python requirements-installed.txt
```

## Current nominal baseline

The completed gait comparison recommends four-command trot for future domain
randomization experiments. It was trained from scratch for 15,052,800 transitions
without domain randomization on the 3.9 kg hardware model. See the master summary
above for all seven policies, yaw averages, and foot-contact results.

```bash
.venv/bin/python experiments/mujoco-rl/play.py \
  experiments/mujoco-rl/runs/gaits-20261206/trot-4/latest.pkl
```

W/S adjust forward/backward speed, Space stops, and R resets.

## Historical motor-only baseline

```bash
.venv/bin/python experiments/mujoco-rl/play.py \
  experiments/mujoco-rl/runs/no-imu-forward-20261201/latest.pkl
```
Use ```w``` to increase linear velocity command up to ```0.30``` m/s. 

Use ```s``` to decrease linear velocity command down to ```-0.30``` m/s. 

## Historical domain-randomized model

```bash
.venv/bin/python experiments/mujoco-rl/play.py \
  experiments/mujoco-rl/runs/no-imu-dr-all-20261201/latest.pkl \
  --randomized --domain-seed 20001
```
Use ```w``` to increase linear velocity command up to ```0.30``` m/s. 

Use ```s``` to decrease linear velocity command down to ```-0.30``` m/s. 
