"""Shared robot and observation definitions for MJX training and MuJoCo playback."""

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from gait import ACTION_GROUPS, HIP_SIGNS, PHASE_OFFSETS

SCENE = Path(__file__).resolve().parents[1] / "mujoco-gait/scene.xml"
FRAME_SIZE = 29


def scene_path(config):
    """Select the versioned scene without rewriting historical checkpoint inputs."""
    return SCENE if config.model_variant == "legacy" else SCENE.with_name("scene-hardware.xml")


@dataclass(frozen=True)
class Config:
    """Fixed physics and task settings, saved with every policy."""

    control_dt: float = 0.02
    simulation_dt: float = 0.0005
    history: int = 5
    action_scale: float = 0.5
    episode_seconds: float = 10.0
    command_seconds: float = 3.0
    forward_limit: float = 0.3
    lateral_limit: float = 0.1
    yaw_limit: float = 0.5
    stand_probability: float = 0.2
    collision_hull_vertices: int = 16
    solver_iterations: int = 8
    line_search_iterations: int = 8
    feet_only_contacts: bool = False
    no_imu: bool = False
    gait_speed_scale: float = 1.0
    gait_max_frequency: float = 2.0
    gait_duty_factor: float = 0.6
    domain_randomization: bool = False
    domain_seed: int = 1
    domain_count: int = 512
    domain_profile: str = "mild"
    model_variant: str = "hardware"
    gait_task: bool = False
    gait: str = "trot"
    gait_phase_offsets: tuple | None = None
    symmetric_actions: bool = False

    def __post_init__(self):
        if self.gait not in PHASE_OFFSETS:
            raise ValueError("Unknown gait")
        if self.gait_phase_offsets is not None:
            object.__setattr__(self, "gait_phase_offsets", tuple(self.gait_phase_offsets))
            if len(self.gait_phase_offsets) != 4 or not all(np.isfinite(x) and 0 <= x < 1 for x in self.gait_phase_offsets):
                raise ValueError("Specify four finite gait phase offsets in [0, 1)")
        if self.gait_task and not self.no_imu:
            raise ValueError("The gait task requires the motor-only actor")
        if not self.gait_task and (self.gait != "trot" or self.gait_phase_offsets is not None or self.symmetric_actions):
            raise ValueError("Custom gaits and shared actions require gait_task")
        if self.symmetric_actions:
            if self.gait not in ACTION_GROUPS:
                raise ValueError("Walk has no simultaneous leg pairs; use four actions")
            groups = np.asarray(ACTION_GROUPS[self.gait])
            if any(np.ptp(np.asarray(self.phase_offsets)[groups == group]) > 1e-8 for group in (0, 1)):
                raise ValueError("Shared-action legs must have equal phase offsets")
        if self.model_variant not in ("legacy", "hardware"):
            raise ValueError("model_variant must be legacy or hardware")
        positive = (self.control_dt, self.simulation_dt, self.action_scale,
                    self.episode_seconds, self.command_seconds)
        if not all(np.isfinite(x) and x > 0 for x in positive):
            raise ValueError("Times and action scale must be finite and positive")
        if self.history < 1 or self.history != int(self.history):
            raise ValueError("history must be a positive integer")
        for duration in (self.control_dt / self.simulation_dt,
                         self.episode_seconds / self.control_dt,
                         self.command_seconds / self.control_dt):
            if duration < 1 or not np.isclose(duration, round(duration)):
                raise ValueError("Control, episode and command times must be integral step counts")
        if not all(np.isfinite(x) and x >= 0 for x in self.command_limits):
            raise ValueError("Command limits must be finite and nonnegative")
        if not 0 <= self.stand_probability <= 1:
            raise ValueError("stand_probability must be in [0, 1]")
        if self.collision_hull_vertices != int(self.collision_hull_vertices) or (
            self.collision_hull_vertices != 0 and self.collision_hull_vertices < 4
        ):
            raise ValueError("collision_hull_vertices must be zero (full) or an integer >= 4")
        if any(x < 1 or x != int(x) for x in (self.solver_iterations, self.line_search_iterations)):
            raise ValueError("Solver iteration limits must be positive integers")
        if self.no_imu and (self.lateral_limit != 0 or self.yaw_limit != 0):
            raise ValueError("The motor-only actor accepts forward/backward commands only")
        if not np.isfinite(self.gait_speed_scale) or self.gait_speed_scale < 0:
            raise ValueError("gait_speed_scale must be finite and nonnegative")
        if not np.isfinite(self.gait_max_frequency) or self.gait_max_frequency <= 0:
            raise ValueError("gait_max_frequency must be finite and positive")
        if not 0.5 <= self.gait_duty_factor < 1:
            raise ValueError("gait_duty_factor must be in [0.5, 1)")
        if self.domain_randomization and (not self.no_imu or not self.feet_only_contacts):
            raise ValueError("Domain randomization requires the motor-only feet-only task")
        if self.domain_count < 1 or self.domain_count != int(self.domain_count):
            raise ValueError("domain_count must be a positive integer")
        if self.domain_profile not in ("mild", "aggressive"):
            raise ValueError("domain_profile must be mild or aggressive")

    @property
    def frame_size(self):
        return 13 if self.no_imu else FRAME_SIZE

    @property
    def observation_sizes(self):
        actor = self.frame_size * self.history + (2 if self.gait_task else 0)
        return {"actor": actor, "critic": actor + (88 if self.no_imu else 7)
                + (68 if self.domain_randomization else 0)}

    @property
    def phase_offsets(self):
        return self.gait_phase_offsets if self.gait_phase_offsets is not None else PHASE_OFFSETS[self.gait]

    @property
    def action_size(self):
        return 2 if self.symmetric_actions else 4

    @property
    def command_slice(self):
        return slice(12, 13) if self.no_imu else slice(22, 25)

    @property
    def command_limits(self):
        return (self.forward_limit, self.lateral_limit, self.yaw_limit)

    @property
    def substeps(self):
        return round(self.control_dt / self.simulation_dt)

    @property
    def episode_steps(self):
        return round(self.episode_seconds / self.control_dt)

    @property
    def command_steps(self):
        return round(self.command_seconds / self.control_dt)


def load_model(config):
    """Add a nose-aligned IMU to the existing MJCF without actuating the knees."""
    if not (SCENE.parent / "assets/base_link.obj").exists():
        raise FileNotFoundError("Run experiments/mujoco-gait/convert.py to generate the chassis mesh")
    spec = mujoco.MjSpec.from_file(str(scene_path(config)))
    if config.feet_only_contacts:
        for geom in spec.geoms:
            if geom.name == "floor":
                geom.contype, geom.conaffinity = 1, 2
            elif geom.name.endswith("_foot_collision"):
                geom.contype, geom.conaffinity = 2, 1
            else:
                geom.contype = geom.conaffinity = 0
    # Decimate convex collision hulls only; rendered CAD triangles remain intact.
    if config.collision_hull_vertices:
        for mesh in spec.meshes:
            if mesh.name != "base_link":  # chassis collision is already a box
                mesh.maxhullvert = config.collision_hull_vertices
    spec.option.timestep = config.simulation_dt
    spec.option.iterations = config.solver_iterations
    spec.option.ls_iterations = config.line_search_iterations
    base = spec.body("base_link")
    base.add_site(name="imu", pos=base.ipos, quat=[0, 0, 0, 1], size=[0.006],
                  rgba=[0.2, 0.6, 1, 1], group=4)
    for name, kind in (("gyro", mujoco.mjtSensor.mjSENS_GYRO),
                       ("accelerometer", mujoco.mjtSensor.mjSENS_ACCELEROMETER),
                       ("local_velocity", mujoco.mjtSensor.mjSENS_VELOCIMETER)):
        spec.add_sensor(name=name, type=kind, objtype=mujoco.mjtObj.mjOBJ_SITE,
                        objname="imu")
    if config.no_imu:
        spec.add_sensor(name="com_velocity", type=mujoco.mjtSensor.mjSENS_SUBTREELINVEL,
                        objtype=mujoco.mjtObj.mjOBJ_BODY, objname="base_link")
    model = spec.compile()
    if (model.nq, model.nv, model.nu, model.ntendon) != (15, 14, 4, 4):
        raise ValueError("Expected a floating base, eight hinges, four hip actuators, and four springs")
    joint_names = [model.joint(i).name for i in range(1, model.njnt)]
    if joint_names != [f"Leg_{leg}_{kind}" for leg in range(1, 5) for kind in ("Hip", "Knee")]:
        raise ValueError("Unexpected encoder ordering")
    for i in range(4):
        joint = model.actuator_trnid[i, 0]
        if model.joint(joint).name != f"Leg_{i + 1}_Hip":
            raise ValueError("Unexpected actuator ordering")
    return model


def observation_frame(joint_pos, joint_vel, gyro, accelerometer, command, last_target, xp=np):
    """Pack only encoders, raw IMU, desired velocity, and previous hip targets."""
    return xp.concatenate((joint_pos, joint_vel, gyro, accelerometer, command, last_target))


def motor_frame(joint_pos, joint_vel, torque, command, xp=np):
    """Pack output-side hip feedback and forward command; no privileged inputs."""
    return xp.concatenate((joint_pos[::2], joint_vel[::2], torque, command[:1]))


def action_targets(action, model, config, xp=np):
    """Map bounded policy actions to hip angles; retain original servo limits."""
    return xp.clip(leg_actions(action, config, xp) * config.action_scale,
                   xp.asarray(model.actuator_ctrlrange[:, 0]),
                   xp.asarray(model.actuator_ctrlrange[:, 1]))


def limit_target_slew(targets, previous, rate, control_dt):
    """Limit native hip-command changes in rad/s; None leaves targets unchanged."""
    if rate is None:
        return targets
    max_step = rate * control_dt
    previous = np.asarray(previous, dtype=np.float64)
    return np.clip(targets, previous - max_step, previous + max_step)


def leg_actions(action, config, xp=np):
    """Expand two physical swing commands with the mirrored hip-axis signs."""
    action = xp.clip(action, -1, 1)
    if config.symmetric_actions:
        action = action[..., xp.asarray(ACTION_GROUPS[config.gait])] * xp.asarray(HIP_SIGNS)
    return action


def settled_data(model):
    """Start every episode from the same reproducible, settled standing state."""
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("stand").id)
    for _ in range(round(1.0 / model.opt.timestep)):
        mujoco.mj_step(model, data)
    data.time = 0
    mujoco.mj_forward(model, data)
    if not np.isfinite(data.qpos).all() or any(w.number for w in data.warning):
        raise RuntimeError("The fixed standing reset is unstable")
    return data
