"""Measure zero-target hip PD standing torques and optionally open the scene."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import mujoco
import numpy as np

from model import Config, load_model


def foot_loads(model, data):
    """Return vertical ground reaction forces on feet 1 through 4, in newtons."""
    floor = model.geom("floor").id
    feet = [model.geom(f"Leg_{leg}_Shin_foot_collision").id for leg in range(1, 5)]
    loads = np.zeros(4)
    for i, contact in enumerate(data.contact):
        pair = (contact.geom1, contact.geom2)
        if floor not in pair:
            continue
        other = pair[1] if pair[0] == floor else pair[0]
        if other in feet:
            force = np.zeros(6)
            mujoco.mj_contactForce(model, data, i, force)
            world = contact.frame.reshape(3, 3).T @ force[:3]
            loads[feet.index(other)] += world[2] * (1 if pair[0] == floor else -1)
    return loads


def measure(model, seconds, window):
    """Run from the airborne stand keyframe and summarize the final window."""
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("stand").id)
    hips = model.actuator_trnid[:, 0]
    qadr, vadr = model.jnt_qposadr[hips], model.jnt_dofadr[hips]
    base = model.body("base_link").id
    records, peaks = [], np.zeros(4)
    max_tilt, pd_error = 0., 0.
    for step in range(round(seconds / model.opt.timestep)):
        data.ctrl[:] = 0.
        mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)
        if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all() or any(w.number for w in data.warning):
            raise RuntimeError("Standing simulation produced nonfinite state or a MuJoCo warning")
        torque = data.actuator_force.copy()  # unit transmission gear: output joint N*m
        expected = np.clip(-30 * data.qpos[qadr] - data.qvel[vadr], -10, 10)
        pd_error = max(pd_error, float(np.max(np.abs(torque - expected))))
        peaks = np.maximum(peaks, np.abs(torque))
        tilt = np.degrees(np.arccos(np.clip(data.xmat[base, 8], -1, 1)))
        max_tilt = max(max_tilt, float(tilt))
        if (step + 1) * model.opt.timestep >= seconds - window:
            records.append(np.r_[torque, data.qpos[qadr], foot_loads(model, data),
                                    np.max(np.abs(data.qvel)), tilt, data.subtree_com[base, 2]])
    values = np.asarray(records)
    legs = []
    for i, location in enumerate(("rear right", "front right", "front left", "rear left")):
        legs.append({"leg": i + 1, "location": location,
                     "mean_torque_nm": float(values[:, i].mean()),
                     "std_torque_nm": float(values[:, i].std()),
                     "min_torque_nm": float(values[:, i].min()),
                     "max_torque_nm": float(values[:, i].max()),
                     "peak_abs_torque_full_run_nm": float(peaks[i]),
                     "mean_hip_angle_deg": float(np.degrees(values[:, i + 4].mean())),
                     "mean_vertical_foot_load_n": float(values[:, i + 8].mean()),
                     "loaded_fraction_above_1n": float(np.mean(values[:, i + 8] > 1))})
    report = {"mass_kg": float(model.body_mass.sum()), "seconds": seconds,
              "measurement_window_seconds": [seconds - window, seconds],
              "simulation_dt": model.opt.timestep,
              "controller": {"target_rad": 0., "kp_nm_per_rad": 30., "kd_nm_s_per_rad": 1.,
                             "torque_limit_nm": 10., "knee_actuation": "passive"},
              "max_pd_formula_error_nm": pd_error, "max_tilt_full_run_deg": max_tilt,
              "max_abs_generalized_velocity_final_window": float(values[:, 12].max()),
              "max_tilt_final_window_deg": float(values[:, 13].max()),
              "mean_com_height_final_window_m": float(values[:, 14].mean()),
              "mujoco_warning_count": sum(w.number for w in data.warning), "legs": legs}
    return data, report


def show(model, data):
    """Keep the settled robot under zero-target PD in an interactive scene."""
    import glfw
    from playback_viewer import PlaybackViewer

    controls = {"paused": False, "reset": False}

    def on_key(key):
        if key == glfw.KEY_SPACE:
            controls["paused"] = not controls["paused"]
        elif key == glfw.KEY_R:
            controls["reset"] = True
        elif key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(viewer.window, True)

    with PlaybackViewer(model, data, on_key) as viewer:
        glfw.set_window_title(viewer.window, "Quadruped hardware model - zero-position PD stand")
        viewer.cam.azimuth, viewer.cam.elevation, viewer.cam.distance = 130, -20, 1.1
        print("Viewer open: Space pause/resume, R restart, drag orbit, scroll zoom, Esc close.", flush=True)
        while viewer.is_running():
            start = time.monotonic()
            if controls["reset"]:
                mujoco.mj_resetDataKeyframe(model, data, model.key("stand").id)
                controls["reset"] = False
            if not controls["paused"]:
                for _ in range(round(1 / (60 * model.opt.timestep))):
                    data.ctrl[:] = 0
                    mujoco.mj_step(model, data)
            mujoco.mj_forward(model, data)
            viewer.cam.lookat[:] = data.subtree_com[model.body("base_link").id]
            labels = "Mass\nHip targets\nPD gains\nHip torque N m (1/2/3/4)\nControls"
            status = (f"{model.body_mass.sum():.3f} kg\n0 / 0 / 0 / 0 rad\nKp 30, Kd 1\n"
                      + " / ".join(f"{t:+.3f}" for t in data.actuator_force)
                      + "\nSpace pause | R reset | Esc close")
            viewer.render(labels, status)
            time.sleep(max(0, 1 / 60 - (time.monotonic() - start)))


def main():
    """Run a reproducible standing measurement with the training model loader."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=20.)
    parser.add_argument("--window", type=float, default=5.)
    parser.add_argument("--simulation-dt", type=float, default=.002)
    parser.add_argument("--model-variant", choices=("hardware", "legacy"), default="hardware")
    parser.add_argument("--feet-only", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--view", action="store_true")
    args = parser.parse_args()
    if not (np.isfinite(args.seconds) and np.isfinite(args.window) and 0 < args.window <= args.seconds):
        parser.error("Require finite 0 < window <= seconds")
    if args.output and args.output.exists():
        parser.error("Refusing to overwrite an existing report")
    config = Config(model_variant=args.model_variant, simulation_dt=args.simulation_dt,
                    feet_only_contacts=args.feet_only)
    model = load_model(config)
    data, report = measure(model, args.seconds, args.window)
    report["config"] = asdict(config)
    text = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as stream:
            stream.write(text)
    print(text, flush=True)
    if args.view:
        show(model, data)


if __name__ == "__main__":
    main()
