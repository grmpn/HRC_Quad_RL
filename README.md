# HRC_Quad_RL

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

## Domain randomized model

```bash
.venv/bin/python experiments/mujoco-rl/play.py \
  experiments/mujoco-rl/runs/no-imu-dr-all-20261201/latest.pkl \
  --randomized --domain-seed 20001
```
