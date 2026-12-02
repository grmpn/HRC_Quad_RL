"""Rigid-leg pendulum estimate and speed-dependent diagonal gait schedule."""

import numpy as np


def pendulum_parameters(model, data):
    """Estimate free hip swing with each stiff knee held at its settled angle."""
    legs = []
    gravity = np.linalg.norm(model.opt.gravity)
    for leg in range(1, 5):
        joint = model.joint(f"Leg_{leg}_Hip").id
        axis, pivot = data.xaxis[joint], data.xanchor[joint]
        bodies = [model.body(f"Leg_{leg}_{part}").id for part in ("Quad", "Shin")]
        mass = model.body_mass[bodies].sum()
        com = np.sum(data.xipos[bodies] * model.body_mass[bodies, None], axis=0) / mass
        radius = np.linalg.norm(np.cross(com - pivot, axis))
        inertia = float(model.dof_armature[model.jnt_dofadr[joint]])
        for body in bodies:
            rotation = data.ximat[body].reshape(3, 3)
            tensor = rotation @ np.diag(model.body_inertia[body]) @ rotation.T
            inertia += axis @ tensor @ axis
            inertia += model.body_mass[body] * np.linalg.norm(np.cross(data.xipos[body] - pivot, axis)) ** 2
        foot = data.geom_xpos[model.geom(f"Leg_{leg}_Shin_foot_collision").id]
        legs.append({"length_m": float(np.linalg.norm(foot - pivot)),
                     "com_radius_m": float(radius), "inertia_kg_m2": float(inertia),
                     "natural_hz": float(np.sqrt(mass * gravity * radius / inertia) / (2 * np.pi))})
    return {"legs": legs, "natural_hz": float(np.mean([leg["natural_hz"] for leg in legs]))}


def schedule(phase, forward, natural_hz, config, xp=np):
    """Return frequency, smooth swing gates, and body-relative swing x velocities."""
    speed = xp.abs(forward)
    moving = xp.clip(speed / 0.05, 0., 1.)
    frequency = xp.minimum(natural_hz * (1 + config.gait_speed_scale * speed / max(config.forward_limit, 1e-6)),
                           config.gait_max_frequency)
    frequency = xp.where(speed > 0.01, frequency, 0.)
    leg_phase = (phase + xp.asarray([0., 0.5, 0., 0.5])) % 1.
    swing_phase = xp.clip((leg_phase - config.gait_duty_factor) / (1 - config.gait_duty_factor), 0., 1.)
    swing = xp.sin(xp.pi * swing_phase) ** 2
    # Integrated swing displacement cancels stance displacement for a rigid leg.
    target = forward * config.gait_duty_factor / (1 - config.gait_duty_factor)
    target = target * (xp.pi / 2) * xp.sin(xp.pi * swing_phase)
    return frequency, moving * swing, target
