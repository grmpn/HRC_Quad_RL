"""Export a trusted PPO checkpoint as a deterministic, normalized ONNX actor."""

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort

from gait import ACTION_GROUPS, HIP_SIGNS, pendulum_parameters
from model import action_targets, load_model, settled_data
from policy import inference_policy, load_checkpoint


def export(checkpoint, output):
    """Write normalization, ELU layers, tanh actions, and bounded hip targets."""
    if output.suffix != ".onnx":
        raise ValueError("Output must have an .onnx extension")
    if output.exists() or output.with_suffix(".json").exists():
        raise FileExistsError(f"Refusing to replace an existing export: {output}")
    payload, config = load_checkpoint(checkpoint)
    model = load_model(config)
    normalizer, actor, _ = payload["params"]
    layers = actor["params"]
    sizes = [config.observation_sizes["actor"], *payload["network"]["policy_hidden_layer_sizes"], 2 * config.action_size]
    if set(layers) != {f"hidden_{i}" for i in range(len(sizes) - 1)}:
        raise ValueError("Unsupported actor parameter layout")
    nodes, constants = [], []

    def constant(name, value, dtype=np.float32):
        constants.append(numpy_helper.from_array(np.asarray(value, dtype=dtype), name))
        return name

    mean, std = np.asarray(normalizer.mean["actor"]), np.asarray(normalizer.std["actor"])
    if not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0):
        raise ValueError("Invalid actor normalizer")
    nodes.append(helper.make_node("Sub", ["observation", constant("mean", mean)], ["centered"]))
    nodes.append(helper.make_node("Div", ["centered", constant("std", std)], ["normalized"]))
    previous = "normalized"
    for i in range(len(sizes) - 1):
        params = layers[f"hidden_{i}"]
        kernel, bias = np.asarray(params["kernel"]), np.asarray(params["bias"])
        if kernel.shape != (sizes[i], sizes[i + 1]) or bias.shape != (sizes[i + 1],):
            raise ValueError(f"Unsupported layer shape: {i}")
        # Deterministic inference only needs the Gaussian means.
        final = i == len(sizes) - 2
        if final:
            kernel, bias = kernel[:, :config.action_size], bias[:config.action_size]
        dense = f"dense_{i}"
        nodes.append(helper.make_node("Gemm", [previous, constant(f"kernel_{i}", kernel),
                                               constant(f"bias_{i}", bias)], [dense]))
        previous = "action" if final else f"elu_{i}"
        nodes.append(helper.make_node("Tanh" if final else "Elu", [dense], [previous]))
    mapped = "action"
    if config.symmetric_actions:
        nodes.append(helper.make_node("Gather", ["action", constant("groups", ACTION_GROUPS[config.gait], np.int64)], ["paired"], axis=1))
        nodes.append(helper.make_node("Mul", ["paired", constant("hip_signs", HIP_SIGNS)], ["leg_action"]))
        mapped = "leg_action"
    nodes.append(helper.make_node("Mul", [mapped, constant("action_scale", config.action_scale)], ["scaled"]))
    nodes.append(helper.make_node("Max", ["scaled", constant("lower", model.actuator_ctrlrange[:, 0])], ["lower_bounded"]))
    nodes.append(helper.make_node("Min", ["lower_bounded", constant("upper", model.actuator_ctrlrange[:, 1])], ["hip_targets"]))
    graph = helper.make_graph(nodes, "quadruped_actor",
        [helper.make_tensor_value_info("observation", TensorProto.FLOAT, ["batch", sizes[0]])],
        [helper.make_tensor_value_info("action", TensorProto.FLOAT, ["batch", config.action_size]),
         helper.make_tensor_value_info("hip_targets", TensorProto.FLOAT, ["batch", 4])],
        initializer=constants)
    exported = helper.make_model(graph, producer_name="HRC_Quad_RL", opset_imports=[helper.make_opsetid("", 17)])
    exported.ir_version = 10
    metadata = {"training_steps": payload["steps"], "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                "model_sha256": payload["model_sha256"], "no_imu": config.no_imu,
                "frame_size": config.frame_size, "history": config.history, "history_order": "newest_first",
                "control_dt": config.control_dt, "command_limits": config.command_limits,
                "gait_task": config.gait_task, "gait": config.gait,
                "gait_phase_offsets": config.phase_offsets, "gait_duty_factor": config.gait_duty_factor,
                "gait_speed_scale": config.gait_speed_scale, "gait_max_frequency": config.gait_max_frequency,
                "natural_hz": pendulum_parameters(model, settled_data(model))["natural_hz"] if config.no_imu else None,
                "actor_clock_fields": ["sin(2*pi*phase)", "cos(2*pi*phase)"] if config.gait_task else [],
                "action_size": config.action_size, "symmetric_actions": config.symmetric_actions,
                "domain_randomization": config.domain_randomization,
                "domain_profile": config.domain_profile,
                "training_randomization": payload.get("randomization"),
                "frame_fields": (["hip_position_rad[4]", "hip_velocity_rad_s[4]", "hip_torque_Nm[4]", "forward_command_m_s"]
                                 if config.no_imu else ["joint_position[8]", "joint_velocity[8]", "gyro[3]", "accelerometer[3]", "command[3]", "last_target[4]"]),
                "joint_order": [f"Leg_{i}_Hip" for i in range(1, 5)],
                "normalization": "included; supply raw output-side SI measurements",
                "outputs": {"action": "normalized [-1, 1]", "hip_targets": "output-side joint radians"},
                "servo": {"kp": 30., "kd": 1., "torque_limit_Nm": 10.}}
    helper.set_model_props(exported, {"contract": json.dumps(metadata)})
    onnx.checker.check_model(exported, full_check=True)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(exported.SerializeToString(), sess_options=options, providers=["CPUExecutionProvider"])
    policy = inference_policy(payload, config)
    rng = np.random.default_rng(0)
    max_error = 0.
    for batch in (1, 64):
        observations = (mean + rng.normal(size=(batch, sizes[0])) * std).astype(np.float32)
        expected = np.asarray(policy({"actor": observations}, jax.random.PRNGKey(0))[0])
        actual, targets = session.run(None, {"observation": observations})
        np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-5)
        np.testing.assert_allclose(targets, action_targets(expected, model, config), atol=2e-5, rtol=2e-5)
        max_error = max(max_error, float(np.max(np.abs(actual - expected))))
    metadata["validation_max_action_error"] = max_error
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(exported.SerializeToString())
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({"output": str(output), "training_steps": payload["steps"], "max_action_error": max_error}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.checkpoint, args.output)


if __name__ == "__main__":
    main()
