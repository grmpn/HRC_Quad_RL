"""Evaluate motor-only policies in native MuJoCo, optionally checking ONNX parity."""

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import mujoco
import numpy as np

from gait import actor_observation, advance_phase, desired_contacts, pendulum_parameters, schedule
from model import action_targets, limit_target_slew, load_model, motor_frame, settled_data
from policy import inference_policy, load_checkpoint


def rollout(model, config, policy, commands, seconds, onnx_policy=None, random_seed=None, slew_rate=None):
    """Test a fixed command or equal-duration command segments from settled standing."""
    if slew_rate is not None and (not np.isfinite(slew_rate) or slew_rate <= 0):
        raise ValueError("slew_rate must be finite and positive")
    data = settled_data(model)
    natural_hz = pendulum_parameters(model, data)["natural_hz"]
    randomization = None
    if random_seed is not None:
        from randomization import NativeRandomization
        randomization = NativeRandomization(model, config, random_seed)
        model, data = randomization.model, randomization.data
    imu = model.site("imu").id
    feet = [model.geom(f"Leg_{leg}_Shin_foot_collision").id for leg in range(1, 5)]
    start = data.subtree_com[1].copy()
    history = None
    if onnx_policy:
        onnx_policy.reset()
    velocities, errors, forces, positions, frequencies, command_trace, torques = [], [], [], [], [], [], []
    target_trace, hip_speeds = [], []
    last_target = np.zeros(4)
    limited_samples = np.zeros(4, dtype=int)
    max_correction = np.zeros(4)
    max_difference = 0.
    fallen = False
    phase = 0.
    desired, phases = [], []
    for step in range(round(seconds / config.control_dt)):
        forward = commands[min(int(step * config.control_dt / seconds * len(commands)), len(commands) - 1)]
        command = np.array([forward, 0., 0.], dtype=np.float32)
        frame = (randomization.frame(command) if randomization else
                 motor_frame(data.qpos[7:], data.qvel[6:], data.actuator_force, command).astype(np.float32))
        if history is None:
            history = np.tile(frame, (config.history, 1))
        else:
            history[1:] = history[:-1].copy()
            history[0] = frame
        action = np.asarray(policy({"actor": actor_observation(history, phase, config)}, jax.random.PRNGKey(0))[0])
        targets = action_targets(action, model, config)
        if onnx_policy:
            # Compare raw actor outputs before the external command limiter.
            other = onnx_policy(frame[:4], frame[4:8], frame[8:12], forward)
            np.testing.assert_allclose(other, targets, atol=2e-5, rtol=2e-5)
            max_difference = max(max_difference, float(np.max(np.abs(other - targets))))
        applied = limit_target_slew(targets, last_target, slew_rate, config.control_dt)
        correction = np.abs(applied - targets)
        limited_samples += correction > 1e-12
        max_correction = np.maximum(max_correction, correction)
        targets = last_target = applied
        target_trace.append(targets.copy())
        if randomization:
            randomization.advance(targets)
        else:
            data.ctrl[:] = targets
            mujoco.mj_step(model, data, nstep=config.substeps)
            mujoco.mj_forward(model, data)
        if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all() or any(w.number for w in data.warning):
            raise RuntimeError(f"Unstable simulation at {data.time}")
        rotation = data.site_xmat[imu].reshape(3, 3)
        velocity = np.r_[data.sensor("com_velocity").data @ rotation, data.sensor("gyro").data[2]]
        error = velocity[[0, 1, 3]] - command
        foot_force = np.zeros(4)
        for index in range(data.ncon):
            force = np.zeros(6)
            mujoco.mj_contactForce(model, data, index, force)
            for leg, geom in enumerate(feet):
                if geom in data.contact[index].geom:
                    foot_force[leg] += np.linalg.norm(force[:3])
        velocities.append(velocity[[0, 1, 3]])
        phase = advance_phase(phase, forward, natural_hz, config)
        desired.append(desired_contacts(phase, forward, config))
        phases.append(float(phase))
        errors.append(error)
        forces.append(foot_force)
        positions.append(data.qpos[7::2].copy())
        hip_speeds.append(np.abs(data.qvel[6::2]).copy())
        torques.append(data.actuator_force.copy())
        frequencies.append(float(schedule(0., forward, natural_hz, config)[0]))
        command_trace.append(float(forward))
        height = randomization.height() if randomization else data.site_xpos[imu, 2]
        fallen = rotation[2, 2] < 0.5 or height < 0.14
        if fallen:
            break
    velocities, errors, forces, positions = map(np.asarray, (velocities, errors, forces, positions))
    # FFT is a diagnostic of realized hip motion, not a claim of footfall cadence.
    settled = positions[len(positions) // 4:]
    spectrum = np.abs(np.fft.rfft((settled - settled.mean(axis=0)) * np.hanning(len(settled))[:, None], axis=0))
    spectrum[0] = 0
    bins = np.fft.rfftfreq(len(settled), config.control_dt)
    result = {"commands": commands, "seconds": float(data.time), "fell": bool(fallen),
              "mean_velocity": velocities.mean(axis=0).tolist(),
              "velocity_rmse": np.sqrt(np.mean(errors ** 2, axis=0)).tolist(),
              "com_displacement_world": (data.subtree_com[1] - start).tolist(),
              "contact_fraction": (forces > 1).mean(axis=0).tolist(),
              "peak_foot_force_N": forces.max(axis=0).tolist(),
              "peak_motor_torque_Nm": np.abs(torques).max(axis=0).tolist(),
              "mean_scheduled_frequency_hz": float(np.mean(frequencies)),
              "dominant_hip_frequency_hz": bins[spectrum.argmax(axis=0)].tolist(),
              "max_onnx_target_error_rad": max_difference if onnx_policy else None,
              "segments": []}
    # Finite differences of commands at 50 Hz, not physical motor velocities.
    # Keep the initial jump from the reset's zero target separate from policy-to-policy changes.
    targets = np.asarray(target_trace, dtype=np.float64)
    slew = np.abs(np.diff(targets, axis=0)) / config.control_dt
    peak_index = np.unravel_index(slew.argmax(), slew.shape) if len(slew) else None
    result["target_slew"] = {
        "control_dt": config.control_dt,
        "samples_per_hip": len(slew),
        "mean_rad_s": slew.mean(axis=0).tolist() if len(slew) else None,
        "std_rad_s": slew.std(axis=0).tolist() if len(slew) else None,
        "peak_rad_s": slew.max(axis=0).tolist() if len(slew) else None,
        "p99_rad_s": np.percentile(slew, 99, axis=0).tolist() if len(slew) else None,
        "above_2_rad_s_samples": (slew > 2.).sum(axis=0).tolist(),
        "startup_from_zero_rad_s": (np.abs(targets[0]) / config.control_dt).tolist(),
        "peak_event": None if peak_index is None else {
            "leg": int(peak_index[1]) + 1,
            "time_seconds": float((peak_index[0] + 1) * config.control_dt),
            "previous_target_rad": float(targets[peak_index]),
            "target_rad": float(targets[peak_index[0] + 1, peak_index[1]]),
        },
    }
    result["peak_hip_velocity_rad_s"] = np.max(hip_speeds, axis=0).tolist()
    result["slew_limiter"] = {
        "rate_limit_rad_s": slew_rate,
        "max_step_rad": None if slew_rate is None else slew_rate * config.control_dt,
        "initial_target_rad": [0.] * 4,
        "samples_per_hip_including_startup": len(targets),
        "limited_samples_per_hip": limited_samples.tolist(),
        "limited_fraction": float(limited_samples.sum() / targets.size),
        "max_correction_rad_per_hip": max_correction.tolist(),
    }
    desired = np.asarray(desired)
    loaded = forces > 1.
    matches = loaded == desired
    result["gait"] = {
        "name": config.gait, "phase_offsets": config.phase_offsets,
        "duty_factor": config.gait_duty_factor, "action_size": config.action_size,
        "contact_match_per_foot": matches.mean(axis=0).tolist(),
        "whole_pattern_match": float(matches.all(axis=1).mean()),
        "stance_contact_recall": ((loaded & desired).sum(axis=0) / np.maximum(desired.sum(axis=0), 1)).tolist(),
        "swing_air_recall": ((~loaded & ~desired).sum(axis=0) / np.maximum((~desired).sum(axis=0), 1)).tolist(),
        "stance_samples": desired.sum(axis=0).tolist(),
        "swing_samples": (~desired).sum(axis=0).tolist(),
        "phase_bin_contact_fraction": [],
    }
    bins_by_phase = np.minimum((np.asarray(phases) * 32).astype(int), 31)
    for index in range(32):
        mask = bins_by_phase == index
        result["gait"]["phase_bin_contact_fraction"].append(loaded[mask].mean(axis=0).tolist() if mask.any() else [None] * 4)
    if randomization:
        result["randomization"] = randomization.description()
    command_trace = np.asarray(command_trace)
    for forward in dict.fromkeys(commands):
        mask = command_trace == forward
        if mask.any():
            result["segments"].append({"command": forward, "samples": int(mask.sum()),
                "mean_velocity": velocities[mask].mean(axis=0).tolist(),
                "velocity_rmse": np.sqrt(np.mean(errors[mask] ** 2, axis=0)).tolist()})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--onnx", type=Path)
    parser.add_argument("--seconds", type=float, default=20.)
    parser.add_argument("--slew-rate", type=float, metavar="RAD_S",
                        help="maximum hip-target change per second (default: unlimited)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--randomized", action="store_true", help="apply the full randomization profile in native MuJoCo")
    parser.add_argument("--domain-profile", choices=("mild", "aggressive"),
                        help="override the checkpoint profile for paired randomized tests")
    parser.add_argument("--seeds", type=int, default=16)
    parser.add_argument("--seed-start", type=int, default=20001)
    args = parser.parse_args()
    if args.domain_profile and not args.randomized:
        parser.error("--domain-profile requires --randomized")
    if args.output.exists():
        parser.error("Output already exists")
    if not np.isfinite(args.seconds) or args.seconds < 1:
        parser.error("--seconds must be finite and >= 1")
    if args.seeds < 1:
        parser.error("--seeds must be positive")
    if args.slew_rate is not None and (not np.isfinite(args.slew_rate) or args.slew_rate <= 0):
        parser.error("--slew-rate must be finite and positive")
    payload, config = load_checkpoint(args.checkpoint)
    if args.domain_profile:
        config = replace(config, domain_profile=args.domain_profile)
    if not config.no_imu:
        parser.error("This evaluator requires a motor-only checkpoint")
    model = load_model(config)
    policy = inference_policy(payload, config)
    runtime = None
    if args.onnx:
        from onnx_policy import MotorPolicy
        runtime = MotorPolicy(args.onnx)
    speeds = [0., *[config.forward_limit * fraction for fraction in (.25, -.25, .5, -.5, 1., -1.)]]
    cases = {f"{speed:+.3f}": [speed] for speed in speeds}
    cases["switch"] = [0., config.forward_limit / 2, 0., -config.forward_limit / 2, 0.]
    results = {}
    for seed in (range(args.seed_start, args.seed_start + args.seeds) if args.randomized else [None]):
        for name, commands in cases.items():
            label = f"{seed}/{name}" if seed is not None else name
            results[label] = rollout(model, config, policy, commands, args.seconds, runtime, seed, args.slew_rate)
            print(json.dumps({"case": label, **results[label]}), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"training_steps": payload["steps"],
        "slew_rate_limit_rad_s": args.slew_rate,
        "evaluation_profile": config.domain_profile if args.randomized else "nominal",
        "results": results}, indent=2) + "\n")


if __name__ == "__main__":
    main()
