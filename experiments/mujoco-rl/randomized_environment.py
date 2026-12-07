"""Motor-only task with episodic physical domains, sensing errors, and disturbances."""

import jax
import jax.numpy as jp
import numpy as np
from mujoco import mjx
from mujoco.mjx._src import math

from environment import Quadruped
from gait import actor_observation
from randomization import get_profile, make_bank, motor_sample, noisy_sample, tilt_quaternion


class RandomizedQuadruped(Quadruped):
    """Keep the actor interface fixed while exposing clean state to the critic."""

    reset_info_keys = Quadruped.reset_info_keys + (
        "domain_id", "actor_history", "noise_rng", "perturb_rng", "motor_sample",
        "last_target", "action_delay", "observation_delay", "ticks", "next_push",
        "push_remaining", "push_force",
    )

    def __init__(self, config):
        super().__init__(config)
        self.profile = get_profile(config.domain_profile)
        bank, parameters, poses, vectors = make_bank(self.model, config.domain_count, config.domain_seed, self.profile)
        self.bank = jax.tree.map(jp.asarray, bank)
        self.parameters = jax.tree.map(jp.asarray, parameters)
        self.poses, self.vectors = jp.asarray(poses), jp.asarray(vectors)
        self.max_delay = int(np.floor(self.profile["total_delay_seconds"][1] / config.simulation_dt + 1e-6))
        self.push_interval = [round(t / self.dt) for t in self.profile["push_interval_seconds"]]
        if self.max_delay >= config.substeps:
            raise ValueError("The maximum total delay must be shorter than a control interval")

    def save_bank(self, path):
        """Save the exact training/evaluation pool for independent inspection."""
        np.savez_compressed(path, **{f"model_{k}": np.asarray(v) for k, v in self.bank.items()},
                            **{f"parameter_{k}": np.asarray(v) for k, v in self.parameters.items()},
                            qpos=np.asarray(self.poses), vectors=np.asarray(self.vectors))

    def domain(self, domain_id):
        model = self.mjx_model.replace(**{name: values[domain_id] for name, values in self.bank.items()})
        return model, {name: values[domain_id] for name, values in self.parameters.items()}

    def height(self, data):
        normal = data.geom_xmat[self.floor, :, 2]
        return jp.dot(data.site_xpos[self.imu] - data.geom_xpos[self.floor], normal)

    def finish_observations(self, state, first=False):
        """Preserve noisy sensor history and append privileged domain information."""
        info = dict(state.info)
        _, params = self.domain(info["domain_id"])
        noise_rng, key = jax.random.split(info["noise_rng"])
        sample = noisy_sample(info["motor_sample"], params, jax.random.normal(key, (12,)), jp, self.profile)
        frame = jp.concatenate((sample, info["command"][:1]))
        history = (jp.tile(frame, (self.config.history, 1)) if first else
                   jp.concatenate((frame[None], info["actor_history"][:-1])))
        privileged = jp.concatenate((self.vectors[info["domain_id"]],
            jp.array([info["action_delay"], info["observation_delay"]]) / max(self.max_delay, 1),
            info["push_force"] / self.profile["push_force_N"][1],
            jp.array([(info["next_push"] - info["ticks"]) * self.dt / self.profile["push_interval_seconds"][1],
                      info["push_remaining"] * self.dt / self.profile["push_duration_seconds"]])))
        info.update(noise_rng=noise_rng, actor_history=history)
        return state.replace(obs={"actor": jp.nan_to_num(actor_observation(history, info["gait_phase"], self.config, jp)),
                                  "critic": jp.concatenate((state.obs["critic"], privileged))}, info=info)

    def reset(self, rng):
        keys = jax.random.split(rng, 9)
        state = super().reset(keys[0])
        index = jax.random.randint(keys[1], (), 0, self.config.domain_count)
        model, params = self.domain(index)
        qpos = self.poses[index]
        data = self.initial.replace(qpos=qpos, qvel=jp.zeros(self.model.nv),
                          qacc_warmstart=jp.zeros(self.model.nv), qfrc_applied=jp.zeros(self.model.nv),
                          xfrc_applied=jp.zeros((self.model.nbody, 6)), ctrl=jp.zeros(4))
        tilt = self.profile["initial_roll_pitch_rad"]
        rotation = tilt_quaternion(jax.random.uniform(keys[2], (2,), minval=-tilt, maxval=tilt), jp)
        pivot = qpos[:3] + math.quat_to_mat(qpos[3:7]) @ model.body_ipos[1]
        qpos = qpos.at[:3].set(pivot + math.quat_to_mat(rotation) @ (qpos[:3] - pivot))
        qpos = qpos.at[3:7].set(math.quat_mul(rotation, qpos[3:7]))
        offset = self.profile["initial_hip_offset_rad"]
        qpos = qpos.at[7::2].add(jax.random.uniform(keys[3], (4,), minval=-offset, maxval=offset))
        data = mjx.kinematics(model, data.replace(qpos=qpos))
        normal = data.geom_xmat[self.floor, :, 2]
        clearance = ((data.geom_xpos[self.feet] - data.geom_xpos[self.floor]) @ normal
                     - model.geom_size[self.feet, 0])
        qpos = data.qpos.at[:3].add(normal * jp.maximum(-jp.min(clearance), 0.))
        data = mjx.forward(model, data.replace(qpos=qpos))
        total_delay = jax.random.randint(keys[4], (), 0, self.max_delay + 1)
        action_delay = jax.random.randint(keys[5], (), 0, total_delay + 1)
        history = jp.tile(self.frame(data, state.info["command"], jp.zeros(4)), (self.config.history, 1))
        info = {**state.info, "domain_id": index, "history": history, "actor_history": history,
                "noise_rng": keys[6], "perturb_rng": keys[7], "motor_sample": motor_sample(model, data, jp),
                "last_target": jp.zeros(4), "action_delay": action_delay,
                "observation_delay": total_delay - action_delay, "ticks": jp.int32(0),
                "next_push": jax.random.randint(keys[8], (), self.push_interval[0], self.push_interval[1] + 1),
                "push_remaining": jp.int32(0), "push_force": jp.zeros(3)}
        state = state.replace(pipeline_state=data, info=info,
                              obs=self.observations(data, history, 0., jp.zeros(4), jp.zeros((4, 3))))
        return self.finish_observations(state, first=True)

    def advance(self, state, targets):
        """Apply substep delays, smooth drivetrain friction, and short external pushes."""
        info = state.info
        model, params = self.domain(info["domain_id"])
        rng, direction_key, amplitude_key, interval_key = jax.random.split(info["perturb_rng"], 4)
        start = info["ticks"] >= info["next_push"]
        angle = jax.random.uniform(direction_key, (), minval=-jp.pi, maxval=jp.pi)
        force = jax.random.uniform(amplitude_key, (), minval=self.profile["push_force_N"][0],
                                  maxval=self.profile["push_force_N"][1]) * jp.array([jp.cos(angle), jp.sin(angle), 0.])
        force = jp.where(start, force, info["push_force"])
        remaining = jp.where(start, round(self.profile["push_duration_seconds"] / self.dt), info["push_remaining"])
        force = jp.where(remaining > 0, force, jp.zeros(3))
        next_push = jp.where(start, info["ticks"] + jax.random.randint(
            interval_key, (), self.push_interval[0], self.push_interval[1] + 1), info["next_push"])
        data = state.pipeline_state.replace(xfrc_applied=jp.zeros((self.model.nbody, 6)).at[1, :3].set(force))

        def substep(i, carry):
            data, sample = carry
            ctrl = jp.where(i < info["action_delay"], info["last_target"], targets)
            friction = -params["coulomb"] * jp.tanh(data.qvel[6:] / self.profile["coulomb_smoothing_rad_s"])
            data = mjx.step(model, data.replace(ctrl=ctrl, qfrc_applied=jp.zeros(self.model.nv).at[6:].set(friction)))
            capture = i == self.config.substeps - 1 - info["observation_delay"]
            return data, jp.where(capture, motor_sample(model, data, jp), sample)

        data, sample = jax.lax.fori_loop(0, self.config.substeps, substep, (data, info["motor_sample"]))
        data = mjx.forward(model, data)
        extra = {"motor_sample": sample, "last_target": targets, "ticks": info["ticks"] + 1,
                 "perturb_rng": rng, "next_push": next_push, "push_force": force,
                 "push_remaining": jp.maximum(remaining - 1, 0)}
        return data, extra

    def step(self, state, action):
        return self.finish_observations(super().step(state, action))
