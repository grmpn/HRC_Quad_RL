"""Brax PPO networks and portable local policy checkpoints."""

from dataclasses import asdict
from functools import partial
import hashlib
from pathlib import Path
import pickle

from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks
import jax
from flax import linen
import numpy as np

from model import Config, FRAME_SIZE, SCENE

NETWORK = {"policy_hidden_layer_sizes": (128, 128, 128),
           "value_hidden_layer_sizes": (256, 256, 256)}
network_factory = partial(networks.make_ppo_networks, **NETWORK, activation=linen.elu,
                          policy_obs_key="actor", value_obs_key="critic")


def model_digest():
    """Hash the source scene and robot XML definitions."""
    return hashlib.sha256(SCENE.read_bytes() + SCENE.with_name("quadruped.xml").read_bytes()).hexdigest()


def save_checkpoint(path, params, config, steps, network=NETWORK):
    """Atomically save normalizer, actor, critic, and their observation contract."""
    path = Path(path)
    params = jax.device_get(params)
    if any(not np.isfinite(leaf).all() for leaf in jax.tree.leaves(params)):
        raise FloatingPointError("Refusing to save nonfinite policy parameters")
    payload = {"format": 3, "config": asdict(config), "network": network,
               "model_sha256": model_digest(), "steps": steps, "params": params}
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(pickle.dumps(payload))
    temporary.replace(path)


def load_checkpoint(path):
    """Read a trusted local checkpoint produced by this training script."""
    payload = pickle.loads(Path(path).read_bytes())
    architecture = payload["network"]
    if payload["format"] not in (2, 3) or set(architecture) != set(NETWORK) or any(
        not sizes or any(not isinstance(size, int) or size < 1 for size in sizes)
        for sizes in architecture.values()
    ):
        raise ValueError("Checkpoint architecture does not match this implementation")
    previous_keys = set(asdict(Config())) - {"feet_only_contacts"}
    if payload["format"] == 2 and set(payload["config"]) == previous_keys:
        # Version 2 always used limb/body/self collisions; never reinterpret it.
        payload["config"] = {**payload["config"], "feet_only_contacts": False}
    if set(payload["config"]) != set(asdict(Config())):
        raise ValueError("Checkpoint configuration schema does not match this implementation")
    if payload["model_sha256"] != model_digest():
        raise ValueError("The MJCF changed since this policy was trained")
    return payload, Config(**payload["config"])


def inference_policy(payload, config):
    """Build an actor-only inference function; no critic inputs are required."""
    size = FRAME_SIZE * config.history
    net = network_factory({"actor": size, "critic": size + 7}, 4,
                          preprocess_observations_fn=running_statistics.normalize,
                          **payload["network"])
    return jax.jit(networks.make_inference_fn(net)(payload["params"], deterministic=True))
