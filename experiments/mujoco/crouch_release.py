"""Interpolate hip targets into a crouch, then release all actuator forces.

Run with .venv/bin/python; add --headless for measurements without the viewer.
The knees remain passive throughout. This baseline does not prescribe a jump.
"""

import argparse
from contextlib import nullcontext
import csv
from pathlib import Path
import time

import mujoco
import numpy as np


SCENE = Path(__file__).with_name("scene.xml")
# World-space rotation signs: leg 2 turns opposite to legs 1, 3, and 4.
HIP_SIGNS = np.array([1, -1, 1, 1])


def parse_args():
    """Read the crouch target, phase durations, and viewing options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crouch-angle", type=float, default=0.4, help="hip target magnitude, radians")
    parser.add_argument("--settle-time", type=float, default=2.0, help="standing duration, seconds")
    parser.add_argument("--crouch-time", type=float, default=1.0, help="interpolation duration, seconds")
    parser.add_argument("--hold-time", type=float, default=0.3, help="hold before release, seconds")
    parser.add_argument("--release-time", type=float, default=2.0, help="observe after release, seconds")
    parser.add_argument("--speed", type=float, default=1.0, help="viewer speed relative to real time")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--csv", type=Path, help="optional trajectory output path")
    args = parser.parse_args()
    for name in ("settle_time", "crouch_time", "release_time", "speed"):
        value = getattr(args, name)
        if not np.isfinite(value) or value <= 0:
            parser.error(f"--{name.replace('_', '-')} must be finite and positive")
    if not np.isfinite(args.hold_time) or args.hold_time < 0:
        parser.error("--hold-time must be finite and nonnegative")
    if not np.isfinite(args.crouch_angle) or not 0 <= args.crouch_angle <= 1.5708:
        parser.error("--crouch-angle must be between 0 and 1.5708 radians")
    return args


def target_at(t, args):
    """Return the phase and cubic interpolation with zero endpoint velocities."""
    target = HIP_SIGNS * args.crouch_angle
    if t < args.settle_time:
        return "stand", np.zeros(4)
    if t < args.settle_time + args.crouch_time:
        u = (t - args.settle_time) / args.crouch_time
        return "crouch", target * u * u * (3 - 2 * u)
    if t < args.settle_time + args.crouch_time + args.hold_time:
        return "hold", target
    return "release", np.zeros(4)


def run(model, data, args, viewer=None):
    """Simulate one attempt and record forces, spring loading, and ground contact."""
    base = model.body("base_link").id
    floor = model.geom("floor").id
    feet = {model.geom(f"Leg_{i}_Shin_foot_collision").id for i in range(1, 5)}
    hips = [model.joint(f"Leg_{i}_Hip").qposadr[0] for i in range(1, 5)]
    knees = [model.joint(f"Leg_{i}_Knee").qposadr[0] for i in range(1, 5)]
    release_at = args.settle_time + args.crouch_time + args.hold_time
    end = release_at + args.release_time
    rows = []
    last_phase = None
    wall_start, next_frame = time.monotonic(), 0.0
    for step in range(int(np.ceil(end / model.opt.timestep))):
        if viewer is not None and not viewer.is_running():
            break
        with viewer.lock() if viewer is not None else nullcontext():
            phase, target = target_at(step * model.opt.timestep, args)
            data.ctrl[:] = target
            if phase == "release":
                # Zero position targets alone would still produce PD torque.
                model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ACTUATION
            else:
                model.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_ACTUATION)
            mujoco.mj_forward(model, data)
            mujoco.mj_subtreeVel(model, data)
            ground_geoms = {
                g for c in data.contact if floor in (c.geom1, c.geom2)
                for g in (c.geom1, c.geom2) if g != floor
            }
            stretch = np.maximum(0, data.ten_length - model.tendon_lengthspring[:, 1])
            row = dict(time=data.time, phase=phase, com_z=data.subtree_com[base, 2],
                       com_vz=data.subtree_linvel[base, 2], grounded=bool(ground_geoms),
                       feet_on_floor=len(ground_geoms & feet),
                       spring_energy=float(0.5 * np.sum(model.tendon_stiffness * stretch**2)),
                       max_actuator_torque=float(np.max(np.abs(data.actuator_force))))
            for i in range(4):
                row.update({f"hip_{i+1}": data.qpos[hips[i]],
                            f"target_{i+1}": data.ctrl[i],
                            f"knee_{i+1}": data.qpos[knees[i]],
                            f"spring_length_{i+1}": data.ten_length[i]})
            rows.append(row)
            if phase != last_phase:
                print(f"{data.time:.3f} s: {phase}; COM {row['com_z']:.3f} m; "
                      f"spring energy {row['spring_energy']:.3f} J", flush=True)
                last_phase = phase
            if phase == "release" and np.any(data.qfrc_actuator):
                raise RuntimeError("Actuator force remained after release")
            mujoco.mj_step(model, data)
            if any(w.number for w in data.warning) or not np.isfinite(data.qpos).all():
                raise RuntimeError(f"Simulation became unstable at {data.time:.3f} s")
        if viewer is not None and data.time >= next_frame:
            viewer.sync()
            time.sleep(max(0, wall_start + data.time / args.speed - time.monotonic()))
            next_frame = data.time + args.speed / 60
    return rows


def summarize(rows, timestep):
    """Report loading and upward flight, counting contact by any robot geometry."""
    released = [row for row in rows if row["phase"] == "release"]
    if not released:
        print("Stopped before torque release.")
        return
    standing = next(row for row in reversed(rows) if row["phase"] == "stand")
    release = released[0]
    peak = max(row["com_z"] for row in released)
    longest_airtime, airtime, upward_takeoff = 0.0, 0.0, False
    takeoff_vz = 0.0
    was_grounded = release["grounded"]
    for row in released:
        if row["grounded"]:
            airtime, was_grounded = 0.0, True
        else:
            if airtime == 0:
                takeoff_vz = row["com_vz"] if was_grounded else 0.0
            airtime += timestep
            longest_airtime = max(longest_airtime, airtime)
            upward_takeoff |= airtime >= 0.01 and takeoff_vz > 0.05
    print(f"COM lowering before release: {1000 * (standing['com_z'] - release['com_z']):.1f} mm")
    print(f"Spring energy: {standing['spring_energy']:.3f} -> {release['spring_energy']:.3f} J "
          f"(change {release['spring_energy'] - standing['spring_energy']:+.3f} J)")
    print(f"Peak COM rise after release: {1000 * (peak - release['com_z']):.1f} mm")
    print(f"Longest time with no ground contact: {longest_airtime:.3f} s")
    print(f"Upward takeoff: {'yes' if upward_takeoff else 'no'}")
    print(f"Maximum actuator torque after release: "
          f"{max(row['max_actuator_torque'] for row in released):.6f} N*m")


def main():
    """Run the baseline in the viewer or headlessly, with optional CSV output."""
    args = parse_args()
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("stand").id)
    if args.headless:
        context = nullcontext(None)
    else:
        from mujoco import viewer as mj_viewer
        context = mj_viewer.launch_passive(model, data)
    with context as viewer:
        if viewer is not None:
            with viewer.lock():
                viewer.cam.lookat[:] = [0.15, 0.07, 0.2]
                viewer.cam.distance = 1.1
                viewer.cam.azimuth, viewer.cam.elevation = 130, -20
        rows = run(model, data, args, viewer)
    if args.csv and rows:
        with args.csv.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved {args.csv}")
    summarize(rows, model.opt.timestep)


if __name__ == "__main__":
    main()
