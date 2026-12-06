# HRC_Quad_RL

[Master experiment summary](experiments/mujoco-rl/EXPERIMENT_SUMMARY.md): velocity
tracking, yaw averages, and per-foot contact percentages for the gait experiments.

## Environment setup

```bash
cd ~/dev/HRC_Quad_RL
uv venv --python 3.12
uv pip sync --python .venv/bin/python requirements-installed.txt
```

## Base model

```bash
.venv/bin/python experiments/mujoco-rl/play.py \
  experiments/mujoco-rl/runs/no-imu-forward-20261201/latest.pkl
```
Use ```w``` to increase linear velocity command up to ```0.30``` m/s. 

Use ```s``` to decrease linear velocity command down to ```-0.30``` m/s. 

## Domain randomized model

```bash
.venv/bin/python experiments/mujoco-rl/play.py \
  experiments/mujoco-rl/runs/no-imu-dr-all-20261201/latest.pkl \
  --randomized --domain-seed 20001
```
Use ```w``` to increase linear velocity command up to ```0.30``` m/s. 

Use ```s``` to decrease linear velocity command down to ```-0.30``` m/s. 
