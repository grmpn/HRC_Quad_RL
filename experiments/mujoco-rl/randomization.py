"""Reproducible physical domains and shared native/MJX perturbation definitions."""

import copy

import mujoco
import numpy as np

# Output-side SI units. Uniform parameters stay fixed throughout each episode.
PARAMETERS = (
    ("mass", [.9] + [.95] * 8, [1.1] + [1.05] * 8),
    ("com", [-.005, -.005, -.003], [.005, .005, .003]),
    ("friction", [.6], [1.2]),
    ("kp", [.9] * 4, [1.1] * 4),
    ("kd", [.9] * 4, [1.1] * 4),
    ("strength", [.9] * 4, [1.] * 4),
    ("damping", [.8] * 8, [1.2] * 8),
    ("armature", [.9] * 4, [1.1] * 4),
    ("coulomb", [.01, .002] * 4, [.05, .01] * 4),
    ("contact", [.8, .9], [1.2, 1.1]),
    ("slope", [-np.pi / 90] * 2, [np.pi / 90] * 2),
    ("position_bias", [-.01] * 4, [.01] * 4),
    ("torque_bias", [-.2] * 4, [.2] * 4),
    ("torque_scale", [.95] * 4, [1.05] * 4),
)
PROFILE = {
    "version": 1,
    "uniform_parameters": {name: {"low": low, "high": high} for name, low, high in PARAMETERS},
    "noise_std": {"position": .003, "velocity": .05, "torque": .1},
    "total_delay_seconds": [0., .01],
    "initial_hip_offset_rad": .02,
    "initial_roll_pitch_rad": float(np.pi / 90),
    "push_force_N": [1., 3.],
    "push_interval_seconds": [3., 6.],
    "push_duration_seconds": .1,
    "coulomb_smoothing_rad_s": .1,
    "spring_randomization": False,
}
AGGRESSIVE_PROFILE = copy.deepcopy(PROFILE)
AGGRESSIVE_PROFILE.update(
    version=2,
    noise_std={"position": .006, "velocity": .1, "torque": .2},
    total_delay_seconds=[0., .016],
    initial_hip_offset_rad=.04,
    initial_roll_pitch_rad=float(np.deg2rad(3)),
    push_force_N=[2., 5.],
)
for _name, _low, _high in (
    ("mass", [.8] + [.9] * 8, [1.2] + [1.1] * 8),
    ("com", [-.01, -.01, -.005], [.01, .01, .005]),
    ("friction", [.3], [1.5]),
    ("kp", [.8] * 4, [1.2] * 4),
    ("kd", [.8] * 4, [1.2] * 4),
    ("strength", [.8] * 4, [1.] * 4),
    ("damping", [.6] * 8, [1.4] * 8),
    ("armature", [.8] * 4, [1.2] * 4),
    ("coulomb", [.005, .001] * 4, [.08, .02] * 4),
    ("contact", [.6, .8], [1.4, 1.2]),
    ("slope", [-float(np.deg2rad(3))] * 2, [float(np.deg2rad(3))] * 2),
    ("position_bias", [-float(np.deg2rad(3))] * 4, [float(np.deg2rad(3))] * 4),
    ("torque_bias", [-.4] * 4, [.4] * 4),
    ("torque_scale", [.9] * 4, [1.1] * 4),
):
    AGGRESSIVE_PROFILE["uniform_parameters"][_name] = {"low": _low, "high": _high}


def get_profile(name="mild"):
    """Return independent, versioned ranges without changing historical profiles."""
    return copy.deepcopy({"mild": PROFILE, "aggressive": AGGRESSIVE_PROFILE}[name])


MODEL_FIELDS = (
    "body_mass", "body_inertia", "body_ipos", "body_subtreemass", "body_invweight0",
    "dof_invweight0", "dof_M0", "tendon_invweight0", "actuator_acc0", "dof_armature",
    "dof_damping", "geom_quat", "geom_friction", "geom_solref", "actuator_gainprm",
    "actuator_biasprm", "actuator_forcerange",
)


def sample_domain(rng, profile=PROFILE):
    """Draw one domain and its 61 normalized privileged parameters."""
    params, vector = {}, []
    for name, bounds in profile["uniform_parameters"].items():
        low, high = bounds["low"], bounds["high"]
        low, high = np.array(low), np.array(high)
        value = rng.uniform(low, high)
        params[name] = value
        vector.extend(2 * (value - low) / (high - low) - 1)
    return params, np.asarray(vector, dtype=np.float32)


def tilt_quaternion(angles, xp=np):
    """Return the quaternion for world roll followed by world pitch."""
    cr, cp = xp.cos(angles / 2)
    sr, sp = xp.sin(angles / 2)
    return xp.stack((cp * cr, cp * sr, sp * cr, -sp * sr))


def apply_domain(nominal, params):
    """Update a private native model and recompute inertial solver constants."""
    model = copy.copy(nominal)
    model.body_mass[1:] *= params["mass"]
    model.body_inertia[1:] *= params["mass"][:, None]
    model.body_ipos[1] += params["com"]
    model.dof_damping[6:] *= params["damping"]
    model.dof_armature[6::2] *= params["armature"]
    model.actuator_gainprm[:, 0] *= params["kp"]
    model.actuator_biasprm[:, 1] *= params["kp"]
    model.actuator_biasprm[:, 2] *= params["kd"]
    # A zero calibration error affects both reported angle and servo position error.
    model.actuator_biasprm[:, 0] -= model.actuator_gainprm[:, 0] * params["position_bias"]
    model.actuator_forcerange[:] *= params["strength"][:, None]
    contacts = [model.geom("floor").id] + [model.geom(f"Leg_{leg}_Shin_foot_collision").id for leg in range(1, 5)]
    model.geom_friction[contacts, 0] = params["friction"][0]
    model.geom_solref[contacts] *= params["contact"]
    floor = model.geom("floor").id
    model.geom_quat[floor] = tilt_quaternion(params["slope"])
    model.geom_sameframe[floor] = 0
    mujoco.mj_setConst(model, mujoco.MjData(model))
    return model


def motor_sample(model, data, xp=np):
    """Evaluate current output-side q/dq/torque without a full dynamics refresh."""
    q, dq = data.qpos[7::2], data.qvel[6::2]
    torque = (model.actuator_gainprm[:, 0] * data.ctrl + model.actuator_biasprm[:, 0]
              + model.actuator_biasprm[:, 1] * q + model.actuator_biasprm[:, 2] * dq)
    torque = xp.clip(torque, model.actuator_forcerange[:, 0], model.actuator_forcerange[:, 1])
    return xp.concatenate((q, dq, torque))


def noisy_sample(sample, params, noise, xp=np, profile=PROFILE):
    """Apply fixed calibration and fresh Gaussian noise to one motor sample."""
    measured = xp.concatenate((sample[:4] + params["position_bias"], sample[4:8],
                               sample[8:] * params["torque_scale"] + params["torque_bias"]))
    std = profile["noise_std"]
    scale = xp.asarray([std["position"]] * 4 + [std["velocity"]] * 4 + [std["torque"]] * 4)
    return measured + scale * noise


def native_settled(model, params, profile=PROFILE):
    """Settle one physical domain including drivetrain friction."""
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("stand").id)
    for _ in range(round(1 / model.opt.timestep)):
        data.qfrc_applied[6:] = -params["coulomb"] * np.tanh(data.qvel[6:] / profile["coulomb_smoothing_rad_s"])
        mujoco.mj_step(model, data)
    data.time = 0
    mujoco.mj_forward(model, data)
    if not np.isfinite(data.qpos).all() or any(w.number for w in data.warning):
        raise RuntimeError("A randomized standing reset is unstable")
    return data


def make_bank(nominal, count, seed, profile=PROFILE):
    """Build a finite pool of consistent models, sampled afresh at every reset."""
    rng = np.random.default_rng(seed)
    fields = {name: [] for name in MODEL_FIELDS}
    parameters = {name: [] for name, _, _ in PARAMETERS}
    poses, vectors = [], []
    for _ in range(count):
        params, vector = sample_domain(rng, profile)
        model = apply_domain(nominal, params)
        data = native_settled(model, params, profile)
        for name in MODEL_FIELDS:
            fields[name].append(getattr(model, name).copy())
        for name in parameters:
            parameters[name].append(params[name])
        poses.append(data.qpos.copy())
        vectors.append(vector)
    arrays = {name: np.asarray(value, dtype=np.float32) for name, value in fields.items()}
    parameters = {name: np.asarray(value, dtype=np.float32) for name, value in parameters.items()}
    return arrays, parameters, np.asarray(poses, dtype=np.float32), np.asarray(vectors)


class NativeRandomization:
    """Apply the same perturbation distributions in native evaluation and playback."""

    def __init__(self, nominal, config, seed):
        self.config, self.seed = config, seed
        self.profile = profile = get_profile(config.domain_profile)
        self.rng = np.random.default_rng(seed)
        self.params, _ = sample_domain(self.rng, profile)
        self.model = apply_domain(nominal, self.params)
        self.data = native_settled(self.model, self.params, profile)
        self.imu, self.floor = self.model.site("imu").id, self.model.geom("floor").id
        feet = [self.model.geom(f"Leg_{leg}_Shin_foot_collision").id for leg in range(1, 5)]
        tilt = profile["initial_roll_pitch_rad"]
        rotation = tilt_quaternion(self.rng.uniform(-tilt, tilt, 2))
        matrix = np.zeros(9)
        mujoco.mju_quat2Mat(matrix, rotation)
        pivot = self.data.xipos[1].copy()
        self.data.qpos[:3] = pivot + matrix.reshape(3, 3) @ (self.data.qpos[:3] - pivot)
        quaternion = np.zeros(4)
        mujoco.mju_mulQuat(quaternion, rotation, self.data.qpos[3:7].copy())
        self.data.qpos[3:7] = quaternion
        offset = profile["initial_hip_offset_rad"]
        self.data.qpos[7::2] += self.rng.uniform(-offset, offset, 4)
        self.data.qvel[:] = 0
        mujoco.mj_kinematics(self.model, self.data)
        normal = self.data.geom_xmat[self.floor].reshape(3, 3)[:, 2]
        clearance = ((self.data.geom_xpos[feet] - self.data.geom_xpos[self.floor]) @ normal
                     - self.model.geom_size[feet, 0])
        self.data.qpos[:3] += normal * max(-clearance.min(), 0.)
        mujoco.mj_forward(self.model, self.data)
        max_delay = int(np.floor(profile["total_delay_seconds"][1] / config.simulation_dt + 1e-6))
        if max_delay >= config.substeps:
            raise ValueError("The maximum total delay must be shorter than a control interval")
        total = self.rng.integers(0, max_delay + 1)
        self.action_delay = int(self.rng.integers(0, total + 1))
        self.observation_delay = int(total - self.action_delay)
        self.push_interval = [round(t / config.control_dt) for t in profile["push_interval_seconds"]]
        self.first_push = int(self.rng.integers(self.push_interval[0], self.push_interval[1] + 1))
        self.initial_rng_state = copy.deepcopy(self.rng.bit_generator.state)
        self.state_spec = mujoco.mjtState.mjSTATE_INTEGRATION
        self.initial_state = np.empty(mujoco.mj_stateSize(self.model, self.state_spec))
        mujoco.mj_getState(self.model, self.data, self.initial_state, self.state_spec)
        self.reset()

    def reset(self):
        """Reproduce the initial domain, pose, noise sequence, and disturbance schedule."""
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_setState(self.model, self.data, self.initial_state, self.state_spec)
        mujoco.mj_forward(self.model, self.data)
        self.rng.bit_generator.state = copy.deepcopy(self.initial_rng_state)
        self.sample = motor_sample(self.model, self.data)
        self.last_target = np.zeros(4)
        self.ticks = self.push_remaining = 0
        self.next_push = self.first_push
        self.push_force = np.zeros(3)

    def frame(self, command):
        measured = noisy_sample(self.sample, self.params, self.rng.normal(size=12), profile=self.profile)
        return np.r_[measured, command[0]].astype(np.float32)

    def advance(self, targets):
        if self.ticks >= self.next_push:
            angle = self.rng.uniform(-np.pi, np.pi)
            self.push_force = self.rng.uniform(*self.profile["push_force_N"]) * np.array([np.cos(angle), np.sin(angle), 0.])
            self.push_remaining = round(self.profile["push_duration_seconds"] / self.config.control_dt)
            self.next_push = self.ticks + int(self.rng.integers(
                self.push_interval[0], self.push_interval[1] + 1))
        self.data.xfrc_applied[:] = 0
        if self.push_remaining > 0:
            self.data.xfrc_applied[1, :3] = self.push_force
        for i in range(self.config.substeps):
            self.data.ctrl[:] = self.last_target if i < self.action_delay else targets
            self.data.qfrc_applied[6:] = -self.params["coulomb"] * np.tanh(
                self.data.qvel[6:] / self.profile["coulomb_smoothing_rad_s"])
            mujoco.mj_step(self.model, self.data)
            if i == self.config.substeps - 1 - self.observation_delay:
                self.sample = motor_sample(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        self.last_target = np.array(targets)
        self.push_remaining = max(self.push_remaining - 1, 0)
        self.ticks += 1

    def height(self):
        normal = self.data.geom_xmat[self.floor].reshape(3, 3)[:, 2]
        return float((self.data.site_xpos[self.imu] - self.data.geom_xpos[self.floor]) @ normal)

    def description(self):
        return {"seed": self.seed, "profile": self.config.domain_profile,
                "parameters": {k: v.tolist() for k, v in self.params.items()},
                "action_delay_seconds": self.action_delay * self.config.simulation_dt,
                "observation_delay_seconds": self.observation_delay * self.config.simulation_dt}
