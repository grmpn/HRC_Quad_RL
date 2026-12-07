"""Brax PPO networks and portable local policy checkpoints."""

from dataclasses import asdict
import copy
from functools import partial
import hashlib
from pathlib import Path
import pickle

from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks
import jax
from flax import linen
import numpy as np

from model import Config, scene_path

NETWORK = {"policy_hidden_layer_sizes": (128, 128, 128),
           "value_hidden_layer_sizes": (256, 256, 256)}
network_factory = partial(networks.make_ppo_networks, **NETWORK, activation=linen.elu,
                          policy_obs_key="actor", value_obs_key="critic")


def model_digest(config):
    """Hash the source scene and robot XML definitions."""
    scene = scene_path(config)
    robot = "quadruped.xml" if config.model_variant == "legacy" else "quadruped-hardware.xml"
    return hashlib.sha256(scene.read_bytes() + scene.with_name(robot).read_bytes()).hexdigest()


def save_checkpoint(path, params, config, steps, network=NETWORK):
    """Atomically save normalizer, actor, critic, and their observation contract."""
    path = Path(path)
    params = jax.device_get(params)
    if any(not np.isfinite(leaf).all() for leaf in jax.tree.leaves(params)):
        raise FloatingPointError("Refusing to save nonfinite policy parameters")
    payload = {"format": 8, "config": asdict(config), "network": network,
               "model_sha256": model_digest(config), "steps": steps, "params": params}
    if config.domain_randomization:
        from randomization import get_profile
        payload["randomization"] = get_profile(config.domain_profile)
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(pickle.dumps(payload))
    temporary.replace(path)


def load_checkpoint(path):
    """Read a trusted local checkpoint produced by this training script."""
    payload = pickle.loads(Path(path).read_bytes())
    architecture = payload["network"]
    if payload["format"] not in (2, 3, 4, 5, 6, 7, 8) or set(architecture) != set(NETWORK) or any(
        not sizes or any(not isinstance(size, int) or size < 1 for size in sizes)
        for sizes in architecture.values()
    ):
        raise ValueError("Checkpoint architecture does not match this implementation")
    new_keys = {"no_imu", "gait_speed_scale", "gait_max_frequency", "gait_duty_factor"}
    dr_keys = {"domain_randomization", "domain_seed", "domain_count"}
    gait_keys = {"gait_task", "gait", "gait_phase_offsets", "symmetric_actions"}
    legacy_keys = set(asdict(Config())) - {"model_variant", "domain_profile"} - gait_keys
    previous_keys = legacy_keys - new_keys - dr_keys - {"feet_only_contacts"}
    if payload["format"] == 2 and set(payload["config"]) == previous_keys:
        # Version 2 always used limb/body/self collisions; never reinterpret it.
        payload["config"] = {**payload["config"], "feet_only_contacts": False}
    if payload["format"] in (2, 3) and set(payload["config"]) == legacy_keys - new_keys - dr_keys:
        payload["config"] = {**payload["config"], **{key: asdict(Config())[key] for key in new_keys}}
    if payload["format"] in (2, 3, 4) and set(payload["config"]) == legacy_keys - dr_keys:
        payload["config"] = {**payload["config"], **{key: asdict(Config())[key] for key in dr_keys}}
    if payload["format"] in (2, 3, 4, 5) and set(payload["config"]) == legacy_keys:
        payload["config"] = {**payload["config"], "model_variant": "legacy"}
    if payload["format"] in (2, 3, 4, 5, 6) and set(payload["config"]) == legacy_keys | {"model_variant"}:
        payload["config"] = {**payload["config"], **{key: asdict(Config())[key] for key in gait_keys}}
    if payload["format"] in (2, 3, 4, 5, 6, 7) and set(payload["config"]) == set(asdict(Config())) - {"domain_profile"}:
        payload["config"] = {**payload["config"], "domain_profile": "mild"}
    if set(payload["config"]) != set(asdict(Config())):
        raise ValueError("Checkpoint configuration schema does not match this implementation")
    config = Config(**payload["config"])
    if payload["model_sha256"] != model_digest(config):
        raise ValueError("The MJCF changed since this policy was trained")
    if payload["config"]["domain_randomization"]:
        from randomization import get_profile
        if payload.get("randomization") != get_profile(config.domain_profile):
            raise ValueError("The randomization profile changed since this policy was trained")
    return payload, config


def expand_critic(params, size):
    """Add zero-weight privileged inputs without changing either learned function."""
    normalizer, actor, critic = params
    extra = size - len(normalizer.mean["critic"])
    if extra == 0:
        return params
    if extra < 0:
        raise ValueError("Cannot shrink a checkpoint critic")
    count = float(normalizer.count.hi) * 2**32 + float(normalizer.count.lo)
    updates = {}
    for name, fill in (("mean", 0.), ("std", 1.), ("summed_variance", count)):
        values = getattr(normalizer, name)
        updates[name] = {**values, "critic": np.concatenate((values["critic"],
                         np.full(extra, fill, dtype=np.float32)))}
    critic = copy.deepcopy(critic)
    layer = critic["params"]["hidden_0"]
    layer["kernel"] = np.pad(layer["kernel"], ((0, extra), (0, 0)))
    return normalizer.replace(**updates), actor, critic


def inference_policy(payload, config):
    """Build an actor-only inference function; no critic inputs are required."""
    net = network_factory(config.observation_sizes, config.action_size,
                          preprocess_observations_fn=running_statistics.normalize,
                          **payload["network"])
    return jax.jit(networks.make_inference_fn(net)(payload["params"], deterministic=True))
