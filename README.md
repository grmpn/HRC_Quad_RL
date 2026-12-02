# HRC_Quad_RL

Standalone MuJoCo and reinforcement-learning workspace, copied on 2026-11-29.
No ROS installation or sibling repository is required.

- `experiments/mujoco-rl/`: MJX/Brax PPO training, native playback, and all saved
  runs, checkpoints, metrics, evaluation summaries, and console/viewer logs.
- `experiments/mujoco-gait/`: gait/jump experiments and the exact model used by
  the saved policies, including the generated chassis OBJ.
- `experiments/mujoco/`: earlier full-body crouch/release experiments and assets.
- `sim_ws/src/leg_assembly/mujoco/`: single-leg experiments.
- `sim_ws/src/*/{meshes,urdf,tools}/`: local CAD/model inputs and regeneration
  tools. This layout preserves relative mesh paths and checkpoint model hashes;
  it is not a ROS workspace. See `sim_ws/src/body_full_assembly/README_FIXES.md`.

A working `.venv/` is already present, recreated with Python 3.12 and the 113
installed packages from the original environment. Console scripts point here;
the environment does not depend on the old repository. Dependency checks and
a 10-second final-policy playback passed, reproducing the recorded forward
velocity of 0.135701099 m/s without a fall. The environment occupies about 5.7 GB.

Use Python 3.12. Recreate the exact installed training environment, including
CUDA 12 packages, from the captured package versions:

```bash
cd ~/dev/HRC_Quad_RL
uv venv --python /usr/bin/python3.12
uv pip sync --python .venv/bin/python requirements-installed.txt
```

For a smaller CPU environment, create the venv and install:

```bash
uv pip install --python .venv/bin/python -r experiments/mujoco-rl/requirements.txt \
  'numpy==2.5.4' 'matplotlib==3.11.2'
```

The copied `pyproject.toml` and `uv.lock` describe only the original base
MuJoCo environment. `uv sync` against them removes the extra training packages;
use the commands above for RL. Runs and generated OBJ assets are present locally
but remain gitignored. After a source-only clone, regenerate assets with the
corresponding `convert.py`; retain the supplied gait XML when using saved policies.

Play the completed 15,052,800-step policy:

```bash
.venv/bin/python experiments/mujoco-rl/play.py experiments/mujoco-rl/runs/feet-baseline/latest.pkl
```

W/S forward/back, A/D lateral, Q/E yaw, Space stop, P pause, R reset, L reload,
Esc close. Forward tracking learned; lateral/yaw tracking remains weak. The
historical results are in `experiments/mujoco-rl/runs/feet-baseline/summary.json`.
See `experiments/mujoco-rl/README.md` for training and headless evaluation.
Use a new output directory for new training runs.

The new **no-IMU forward/backward policy** completed 15,052,800 transitions on
2026-12-01 without domain randomization. Its actor uses only four hip motor
positions, velocities, torques, and the forward command. The privileged critic
retains simulator state. All eight 20-second native tests survived, with mean
speeds +0.153/-0.122 m/s for +/-0.15 commands and +0.298/-0.278 for +/-0.30.
Low-speed reverse remains weak, and the gait often unloads one foot instead of
following the intended pendulum cadence. See the experiment README for details.

```bash
.venv/bin/python experiments/mujoco-rl/play.py \
  experiments/mujoco-rl/runs/no-imu-forward-20261201/latest.pkl
```

The run also contains `actor.onnx`, its input/output contract in `actor.json`,
and evaluation results/plots. `export_onnx.py` exports trusted checkpoints with
normalization included; `onnx_policy.py` runs the motor-only policy using NumPy
and ONNX Runtime. Optional dependencies are in
`experiments/mujoco-rl/requirements-onnx.txt`.

The **randomized no-IMU fine-tune** completed another 15,052,800 transitions
(30,105,600 total) with mass/inertia, COM, friction, actuator, sensor, latency,
contact, slope, push, and initial-pose variations enabled together. Springs
remain fixed. In paired native tests across 16 fresh domains and eight command
cases, completed 20-second trials improved from **113/128 to 128/128**. Mean
per-trial forward RMSE decreased from **0.07794 to 0.03411 m/s**; considering
only trials both policies completed, it decreased from 0.06660 to 0.03351 m/s.
All eight nominal tests also survived, with substantially better low-speed
reverse. The run includes the validated ONNX export, evaluation JSONs, and
`comparison.png`/`.svg`; see the experiment README for ranges and results.

```bash
.venv/bin/python experiments/mujoco-rl/play.py \
  experiments/mujoco-rl/runs/no-imu-dr-all-20261201/latest.pkl \
  --randomized --domain-seed 20001
```

Omit `--randomized --domain-seed 20001` for nominal physics. W/S adjusts the
forward/backward command, Space stops, and R repeats the same randomized trial.
Change the domain seed to try another combination. These are simulation results;
the actor still uses only hip motor feedback and the forward command.

Source provenance: working tree at `a894401`, latest RL code from local branch
`RL-baseline` (`5b1f2ca`), and earlier MuJoCo code from `explore` (`e323333`).
Training artifacts were copied byte for byte. Original paths appearing inside
historical logs/configuration are retained as provenance, not runtime dependencies.
The original repository and Git history remain in `~/dev/HRC_Quadroped`.
