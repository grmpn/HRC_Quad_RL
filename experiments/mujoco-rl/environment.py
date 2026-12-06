"""Hip-only MJX locomotion task with asymmetric Brax observations."""

import jax
import jax.numpy as jp
from mujoco import mjx
from mujoco.mjx._src import support
from brax.envs.base import Env, State, Wrapper
from brax.envs.wrappers import training as wrappers

from gait import actor_observation, advance_phase, contact_tracking, pendulum_parameters, schedule
from model import Config, action_targets, leg_actions, load_model, motor_frame, observation_frame, settled_data

REWARD_WEIGHTS = {
    "tracking_linear": 1.5,
    "tracking_yaw": 0.5,
    "upright": -1.0,
    "vertical_velocity": -2.0,
    "roll_pitch_rate": -0.05,
    "height": -5.0,
    "torque": -0.0002,
    "joint_speed": -0.0001,
    "action_rate": -0.01,
    "joint_limits": -1.0,
    "stand_still": -0.5,
    "alive": 0.2,
    "fall": -5.0,
}

GAIT_WEIGHTS = {"swing_velocity": 0.6, "swing_contact_force": -0.4,
                "stance_slip": -0.1, "contact_overload": -0.1}


def reward_weights(config):
    """Keep historical rewards unchanged when loading an IMU policy."""
    weights = {**REWARD_WEIGHTS, **(GAIT_WEIGHTS if config.no_imu else {})}
    if config.gait_task:
        del weights["tracking_yaw"]
        weights.update(lateral_velocity=-5., yaw_rate=-.5, contact_tracking=1.)
    return weights


class Quadruped(Env):
    """Track nose-frame planar velocity and yaw with four hip position servos."""

    reset_info_keys = ("rng", "command", "command_age", "history", "last_action", "gait_phase")

    def __init__(self, config=Config()):
        self.config = config
        self.model = load_model(config)
        self.mjx_model = mjx.put_model(self.model, impl="jax")
        data = settled_data(self.model)
        self.initial = mjx.put_data(self.model, data, impl="jax")
        self.imu = self.model.site("imu").id
        self.nominal_height = float(data.site_xpos[self.imu, 2])
        self.nominal_joints = jp.array(data.qpos[7:])
        self.joint_bounds = jp.array(self.model.jnt_range[1:])
        self.sensor_slices = {
            name: slice(int(self.model.sensor(name).adr[0]),
                        int(self.model.sensor(name).adr[0]) + 3)
            for name in ("gyro", "accelerometer", "local_velocity")
        }
        self.weights = reward_weights(config)
        if config.no_imu:
            adr = int(self.model.sensor("com_velocity").adr[0])
            self.sensor_slices["com_velocity"] = slice(adr, adr + 3)
            self.feet = jp.array([self.model.geom(f"Leg_{leg}_Shin_foot_collision").id for leg in range(1, 5)])
            self.floor = self.model.geom("floor").id
            self.pendulum = pendulum_parameters(self.model, data)
            self.natural_hz = self.pendulum["natural_hz"]
            self.force_scale = float(self.model.body_mass.sum() * 9.81 / 2)

    @property
    def observation_size(self):
        return self.config.observation_sizes

    @property
    def action_size(self):
        return self.config.action_size

    @property
    def backend(self):
        return "mjx"

    @property
    def dt(self):
        return self.config.control_dt

    def sample_command(self, rng):
        """Sample the task, without perturbing physics, state, or sensors."""
        velocity_key, stand_key = jax.random.split(rng)
        command = jax.random.uniform(velocity_key, (3,), minval=-1, maxval=1)
        command *= jp.array(self.config.command_limits)
        return jp.where(jax.random.uniform(stand_key) < self.config.stand_probability,
                        jp.zeros(3), command)

    def sensor(self, data, name):
        return data.sensordata[self.sensor_slices[name]]

    def frame(self, data, command, last_target):
        if self.config.no_imu:
            return motor_frame(data.qpos[7:], data.qvel[6:], data.actuator_force, command, jp)
        return observation_frame(data.qpos[7:], data.qvel[6:], self.sensor(data, "gyro"),
                                 self.sensor(data, "accelerometer"), command, last_target, jp)

    def gravity(self, data):
        return data.site_xmat[self.imu].T @ jp.array([0., 0., -1.])

    def height(self, data):
        """Return base height above the nominal horizontal floor."""
        return data.site_xpos[self.imu, 2]

    def advance(self, state, targets):
        """Integrate one control interval and refresh endpoint sensors."""
        data = state.pipeline_state.replace(ctrl=targets)
        data = jax.lax.fori_loop(0, self.config.substeps,
                                 lambda _, d: mjx.step(self.mjx_model, d), data)
        return mjx.forward(self.mjx_model, data), {}

    def foot_forces(self, data):
        """Sum decoded floor-contact force magnitudes for each foot, in newtons."""
        forces, indices = support.contact_force_dim(self.mjx_model, data, 3)
        contact = data._impl.contact
        geoms = contact.geom[indices]
        touching = (contact.dist[indices] <= 0) & jp.any(geoms == self.floor, axis=1)
        matches = jp.any(geoms[:, :, None] == self.feet[None, None, :], axis=1)
        return jp.sum(matches * (touching * jp.linalg.norm(forces[:, :3], axis=1))[:, None], axis=0)

    def observations(self, data, history, phase=0., last_action=None, foot_velocity=None):
        actor = actor_observation(history, phase, self.config, jp)
        if self.config.no_imu:
            rotation = data.site_xmat[self.imu]
            frequency, _, _ = schedule(phase, history[0, 12], self.natural_hz, self.config, jp)
            feet = (data.geom_xpos[self.feet] - data.site_xpos[self.imu]) @ rotation
            critic = jp.concatenate((actor, data.qpos[2:], data.qvel, data.qacc,
                                     self.sensor(data, "gyro"), self.sensor(data, "accelerometer"),
                                     self.sensor(data, "com_velocity") @ rotation, self.gravity(data),
                                     feet.reshape(-1), foot_velocity.reshape(-1), self.foot_forces(data),
                                     jp.array([jp.sin(2 * jp.pi * phase), jp.cos(2 * jp.pi * phase), frequency]),
                                     last_action))
            return {"actor": actor, "critic": critic}
        critic = jp.concatenate((actor, self.gravity(data), self.sensor(data, "local_velocity"),
                                 data.site_xpos[self.imu, 2:3]))
        return {"actor": actor, "critic": critic}

    def reset(self, rng):
        rng, key = jax.random.split(rng)
        command = self.sample_command(key)
        history = jp.tile(self.frame(self.initial, command, jp.zeros(4)), (self.config.history, 1))
        info = {"rng": rng, "command": command, "command_age": jp.int32(0),
                "history": history, "last_action": jp.zeros(4), "gait_phase": jp.float32(0)}
        metrics = {name: jp.float32(0) for name in self.weights}
        metrics.update({name: jp.float32(0) for name in ("error_forward", "error_lateral", "error_yaw")})
        if self.config.no_imu:
            metrics.update({name: jp.float32(0) for name in ("gait_frequency", "foot_force_max")})
        return State(self.initial, self.observations(self.initial, history, 0., jp.zeros(4), jp.zeros((4, 3))),
                     jp.float32(0), jp.float32(0), metrics, info)

    def step(self, state, action):
        """Apply one 50 Hz target, reward its command, then advance sensor history."""
        action = jp.clip(action, -1., 1.)
        targets = action_targets(action, self.model, self.config, jp)
        action = leg_actions(action, self.config, jp)
        data, extra_info = self.advance(state, targets)
        velocity = self.sensor(data, "local_velocity")
        if self.config.no_imu:
            velocity = self.sensor(data, "com_velocity") @ data.site_xmat[self.imu]
        gyro = self.sensor(data, "gyro")
        gravity = self.gravity(data)
        height = self.height(data)
        finite = jp.all(jp.isfinite(data.qpos)) & jp.all(jp.isfinite(data.qvel))
        finite &= jp.all(jp.isfinite(data.sensordata))
        fallen = (gravity[2] > -0.5) | (height < 0.14) | ~finite
        error = jp.concatenate((velocity[:2], gyro[2:3])) - state.info["command"]
        terms = {
            "tracking_linear": jp.exp(-jp.sum(error[:2] ** 2) / (0.04 if self.config.no_imu else 0.25)),
            "tracking_yaw": jp.exp(-error[2] ** 2 / 0.25),
            "upright": jp.sum(gravity[:2] ** 2),
            "vertical_velocity": velocity[2] ** 2,
            "roll_pitch_rate": jp.sum(gyro[:2] ** 2),
            "height": (height - self.nominal_height) ** 2,
            "torque": jp.sum(data.actuator_force ** 2),
            "joint_speed": jp.sum(data.qvel[6:] ** 2),
            "action_rate": jp.sum((action - state.info["last_action"]) ** 2),
            "joint_limits": jp.sum(jp.maximum(self.joint_bounds[:, 0] - data.qpos[7:], 0)
                                   + jp.maximum(data.qpos[7:] - self.joint_bounds[:, 1], 0)),
            "stand_still": jp.sum((data.qpos[7:] - self.nominal_joints) ** 2)
                           * (jp.linalg.norm(state.info["command"]) < 0.01),
            "alive": jp.float32(1),
            "fall": fallen.astype(jp.float32),
        }
        if self.config.gait_task:
            terms["tracking_linear"] = jp.exp(-error[0] ** 2 / .04)
            del terms["tracking_yaw"]
            terms.update(lateral_velocity=velocity[1] ** 2, yaw_rate=gyro[2] ** 2)
        phase = state.info["gait_phase"]
        foot_velocity = jp.zeros((4, 3))
        if self.config.no_imu:
            frequency, _, _ = schedule(phase, state.info["command"][0], self.natural_hz, self.config, jp)
            phase = advance_phase(phase, state.info["command"][0], self.natural_hz, self.config, jp)
            _, swing, target = schedule(phase, state.info["command"][0], self.natural_hz, self.config, jp)
            foot_velocity = ((data.geom_xpos[self.feet] - state.pipeline_state.geom_xpos[self.feet]) / self.dt
                             @ data.site_xmat[self.imu])
            relative_velocity = foot_velocity[:, 0] - velocity[0]
            forces = self.foot_forces(data)
            terms.update({
                "swing_velocity": jp.mean(swing * jp.exp(-((relative_velocity - target) / 0.15) ** 2)),
                "swing_contact_force": jp.mean(swing * (1 - jp.exp(-(forces / self.force_scale) ** 2))),
                "stance_slip": jp.mean((1 - swing) * (1 - jp.exp(-jp.sum(foot_velocity[:, :2] ** 2, axis=1) / 0.01))),
                "contact_overload": jp.mean(jp.maximum(forces / self.force_scale - 2, 0) ** 2),
            })
            if self.config.gait_task:
                terms["contact_tracking"] = contact_tracking(forces, phase, state.info["command"][0], self.config, jp)
        metrics = {name: jp.nan_to_num(value * self.weights[name] * self.dt,
                                      nan=0., posinf=0., neginf=0.)
                   for name, value in terms.items()}
        reward = sum(metrics.values())
        metrics.update({f"error_{name}": jp.nan_to_num(jp.abs(error[i]), nan=1., posinf=1.)
                        for i, name in enumerate(("forward", "lateral", "yaw"))})
        if self.config.no_imu:
            metrics.update(gait_frequency=frequency, foot_force_max=jp.max(forces))
        rng, key = jax.random.split(state.info["rng"])
        age = state.info["command_age"] + 1
        change = age >= self.config.command_steps
        command = jp.where(change, self.sample_command(key), state.info["command"])
        frame = jp.nan_to_num(self.frame(data, command, targets), nan=0., posinf=0., neginf=0.)
        history = jp.concatenate((frame[None], state.info["history"][:-1]))
        info = {**state.info, **extra_info, "rng": rng, "command": command, "command_age": jp.where(change, 0, age),
                "history": history, "last_action": action, "gait_phase": phase}
        obs = jax.tree.map(lambda x: jp.nan_to_num(x, nan=0., posinf=0., neginf=0.),
                           self.observations(data, history, phase, action, foot_velocity))
        return state.replace(pipeline_state=data, obs=obs, reward=reward,
                             done=fallen.astype(jp.float32),
                             metrics={**state.metrics, **metrics}, info=info)


class FullResetWrapper(Wrapper):
    """Reset command, history, and previous action together with the physics."""

    def reset(self, rng):
        return self.env.reset(rng)

    def step(self, state, action):
        state.info["steps"] = jp.where(state.done, 0, state.info["steps"])
        state = self.env.step(state.replace(done=jp.zeros_like(state.done)), action)
        fresh = self.env.reset(state.info["rng"])

        def choose(reset, current):
            mask = state.done.reshape(state.done.shape + (1,) * (current.ndim - state.done.ndim))
            return jp.where(mask, reset, current)

        info = dict(state.info)
        for key in self.env.unwrapped.reset_info_keys:
            info[key] = jax.tree.map(choose, fresh.info[key], info[key])
        return state.replace(
            pipeline_state=jax.tree.map(choose, fresh.pipeline_state, state.pipeline_state),
            obs=jax.tree.map(choose, fresh.obs, state.obs), info=info,
        )


def wrap_for_training(env, episode_length, action_repeat=1, randomization_fn=None):
    """Use Brax batching/timeouts and reset all policy memory on episode boundaries."""
    if randomization_fn is not None or action_repeat != 1:
        raise ValueError("This baseline uses fixed physics and one action per control step")
    return FullResetWrapper(wrappers.EpisodeWrapper(wrappers.VmapWrapper(env), episode_length, 1))
