"""Run a trained PPO actor in a keyboard-controlled native MuJoCo window."""

import argparse
from dataclasses import replace
from contextlib import nullcontext
import json
import os
from pathlib import Path
from queue import SimpleQueue
import time

# A small actor runs comfortably on CPU, leaving the GPU available for training.
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import mujoco
import numpy as np

from gait import actor_observation, advance_phase, pendulum_parameters
from model import action_targets, limit_target_slew, load_model, motor_frame, observation_frame, settled_data
from policy import inference_policy, load_checkpoint

KEY_COMMANDS = {ord("W"): (0, 0.05), ord("S"): (0, -0.05),
                ord("A"): (1, 0.05), ord("D"): (1, -0.05),
                ord("Q"): (2, 0.1), ord("E"): (2, -0.1)}


def adjust_command(command, key, limits):
    """Increment a latched velocity command; Space commands a standstill."""
    command = command.copy()
    if key == ord(" "):
        command[:] = 0
    elif key in KEY_COMMANDS:
        axis, delta = KEY_COMMANDS[key]
        command[axis] += delta
    return np.clip(command, -np.asarray(limits), limits)


def main():
    """Use exactly the training actor inputs and servo targets during playback."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--duration", type=float, help="simulated seconds (headless default: 10)")
    parser.add_argument("--command", type=float, nargs=3, default=(0, 0, 0), metavar=("VX", "VY", "YAW"))
    parser.add_argument("--speed", type=float, default=1.)
    parser.add_argument("--slew-rate", type=float, metavar="RAD_S",
                        help="maximum hip-target change per second (default: unlimited)")
    parser.add_argument("--randomized", action="store_true", help="apply the complete training randomization profile")
    parser.add_argument("--domain-profile", choices=("mild", "aggressive"),
                        help="override the checkpoint profile for randomized playback")
    parser.add_argument("--domain-seed", type=int, default=20001)
    args = parser.parse_args()
    if args.domain_profile and not args.randomized:
        parser.error("--domain-profile requires --randomized")
    if not np.isfinite(args.speed) or args.speed <= 0:
        parser.error("--speed must be finite and positive")
    if args.slew_rate is not None and (not np.isfinite(args.slew_rate) or args.slew_rate <= 0):
        parser.error("--slew-rate must be finite and positive")
    if args.duration is not None and (not np.isfinite(args.duration) or args.duration <= 0):
        parser.error("--duration must be finite and positive")
    if args.headless and args.duration is None:
        args.duration = 10.
    payload, config = load_checkpoint(args.checkpoint)
    if args.domain_profile:
        config = replace(config, domain_profile=args.domain_profile)
    if not np.isfinite(args.command).all() or np.any(np.abs(args.command) > config.command_limits):
        parser.error(f"Command must be within trained ranges +/- {config.command_limits}")
    model = load_model(config)
    data = settled_data(model)
    natural_hz = pendulum_parameters(model, data)["natural_hz"] if config.no_imu else 0.
    phase = 0.
    randomization = None
    if args.randomized:
        if not config.no_imu:
            parser.error("Randomized playback requires a motor-only actor")
        from randomization import NativeRandomization
        randomization = NativeRandomization(model, config, args.domain_seed)
        model, data = randomization.model, randomization.data
        print(f"Randomized domain: {args.domain_seed}", flush=True)
    state_spec = mujoco.mjtState.mjSTATE_INTEGRATION
    initial_state = np.empty(mujoco.mj_stateSize(model, state_spec))
    mujoco.mj_getState(model, data, initial_state, state_spec)
    imu = model.site("imu").id
    policy = inference_policy(payload, config)
    key = jax.random.PRNGKey(0)
    command = np.array(args.command, dtype=np.float32)
    last_target = np.zeros(4)
    slew_label = ("Slew: unlimited" if args.slew_rate is None else
                  f"Slew: {args.slew_rate:g} rad/s ({args.slew_rate * config.control_dt:g} rad/step)")

    def frame():
        if randomization:
            return randomization.frame(command)
        if config.no_imu:
            return motor_frame(data.qpos[7:], data.qvel[6:], data.actuator_force, command).astype(np.float32)
        return observation_frame(data.qpos[7:], data.qvel[6:], data.sensor("gyro").data,
                                 data.sensor("accelerometer").data, command, last_target).astype(np.float32)

    history = np.tile(frame(), (config.history, 1))
    # Compile before starting the wall clock or opening the window.
    jax.block_until_ready(policy({"actor": actor_observation(history, phase, config)}, key))
    events = SimpleQueue()
    paused = False
    close = False
    fallen = False
    ticks = 0
    print(f"Policy: {payload['steps']:,} training steps | command limits {config.command_limits}", flush=True)
    print(slew_label, flush=True)
    print("W/S forward/back | A/D left/right | Q/E yaw | Space stop | P pause | R reset | L reload policy | Esc exit", flush=True)
    if args.headless:
        context = nullcontext(None)
    else:
        from playback_viewer import PlaybackViewer
        # Simulate handles its shortcuts before key_callback, so it cannot
        # reserve WASD/QE for commands. Own the window's input instead.
        context = PlaybackViewer(model, data, events.put, repeat_keys=KEY_COMMANDS)
    initial_position = data.site_xpos[imu].copy()
    squared_error = np.zeros(3)
    velocity_sum = np.zeros(3)
    samples = 0
    with context as window:
        deadline = time.monotonic()
        while not close and (window is None or window.is_running()):
            while not events.empty():
                event = events.get()
                if event == 256:
                    close = True
                elif event == ord("P"):
                    paused = not paused
                elif event in (ord("R"), ord("L")):
                    if event == ord("L"):
                        updated, updated_config = load_checkpoint(args.checkpoint)
                        if args.domain_profile:
                            updated_config = replace(updated_config, domain_profile=args.domain_profile)
                        if updated_config != config:
                            print("Checkpoint configuration changed; reopen the viewer to load it.", flush=True)
                            continue
                        payload = updated
                        policy = inference_policy(payload, config)
                        print(f"Reloaded policy at {payload['steps']:,} training steps.", flush=True)
                    if randomization:
                        randomization.reset()
                    else:
                        mujoco.mj_resetData(model, data)
                        mujoco.mj_setState(model, data, initial_state, state_spec)
                    command[:], last_target[:] = args.command, 0
                    phase = 0.
                    mujoco.mj_forward(model, data)
                    history[:] = frame()
                    initial_position = data.site_xpos[imu].copy()
                    squared_error[:] = velocity_sum[:] = 0
                    samples = 0
                    paused = fallen = False
                    ticks = 0
                    deadline = time.monotonic()
                else:
                    command = adjust_command(command, event, config.command_limits)
            if not paused and not close:
                # New keyboard commands enter the most recent frame immediately.
                history[0, config.command_slice] = command[:1] if config.no_imu else command
                action, _ = policy({"actor": actor_observation(history, phase, config)}, key)
                target = np.asarray(action_targets(np.asarray(action), model, config), dtype=np.float32)
                last_target = limit_target_slew(target, last_target, args.slew_rate, config.control_dt)
                if randomization:
                    randomization.advance(last_target)
                else:
                    data.ctrl[:] = last_target
                    mujoco.mj_step(model, data, nstep=config.substeps)
                ticks += 1
                if config.no_imu:
                    phase = advance_phase(phase, command[0], natural_hz, config)
                mujoco.mj_forward(model, data)
                if not np.isfinite(data.qpos).all() or any(w.number for w in data.warning):
                    raise RuntimeError(f"Unstable native simulation at {data.time:.3f} s")
                history[1:] = history[:-1].copy()
                history[0] = frame()
                linear = (data.sensor("com_velocity").data @ data.site_xmat[imu].reshape(3, 3)
                          if config.no_imu else data.sensor("local_velocity").data)
                measured = np.r_[linear[:2], data.sensor("gyro").data[2]]
                squared_error += (measured - command) ** 2
                velocity_sum += measured
                samples += 1
                height = randomization.height() if randomization else data.site_xpos[imu, 2]
                fallen = data.site_xmat[imu].reshape(3, 3)[2, 2] < 0.5 or height < 0.14
                if fallen:
                    paused = True
                    print(f"Fall at {data.time:.2f} s; press R to reset.", flush=True)
            if window is not None:
                window.cam.lookat[:] = data.site_xpos[imu]
                measured = np.r_[data.sensor("local_velocity").data[:2], data.sensor("gyro").data[2]]
                window.render(
                    f"PPO | {payload['steps']:,} training steps | t={data.time:.1f}s\n"
                    f"Command vx/vy/yaw: {command[0]:+.2f} / {command[1]:+.2f} / {command[2]:+.2f}\n"
                    f"Measured: {measured[0]:+.2f} / {measured[1]:+.2f} / {measured[2]:+.2f}\n"
                    f"{slew_label}\n"
                    "W/S: forward/back  A/D: lateral  Q/E: yaw\n"
                    "Space: stop  P: pause  R: reset  L: reload policy  Esc: close\n"
                    "Mouse: left drag to orbit, scroll to zoom",
                    "FALL - press R" if fallen else ("PAUSED" if paused else ""))
                deadline += config.control_dt / args.speed
                time.sleep(max(0, deadline - time.monotonic()))
                deadline = max(deadline, time.monotonic() - config.control_dt)
            if args.duration is not None and ticks >= int(np.ceil(args.duration / config.control_dt)):
                break
            if args.headless and fallen:
                break
    summary = {"training_steps": payload["steps"], "seconds": float(data.time), "fell": bool(fallen),
               "slew_rate_limit_rad_s": args.slew_rate,
               "command": command.tolist(), "displacement_world": (data.site_xpos[imu] - initial_position).tolist(),
               "mean_velocity": (velocity_sum / samples).tolist() if samples else [],
               "velocity_rmse": np.sqrt(squared_error / samples).tolist() if samples else []}
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
