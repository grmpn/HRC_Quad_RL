"""Run a sinusoidal hip-only trot in the viewer or with --headless."""

import argparse
from contextlib import nullcontext
from pathlib import Path
import time

import mujoco
import numpy as np


SCENE = Path(__file__).with_name("scene.xml")
# Legs 1/3 and 2/4 are diagonal pairs; hip 2 has the opposite joint axis.
HIP_SIGNS = np.array([1, -1, 1, 1])
PHASES = np.array([0, np.pi, 0, np.pi])
SETTLE_TIME = 1.0
RAMP_TIME = 1.0


def parse_args():
    """Read gait parameters and playback options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--amplitude", type=float, default=0.18, help="hip swing amplitude, rad")
    parser.add_argument("--frequency", type=float, default=3.0, help="stride frequency, Hz")
    parser.add_argument("--offset", type=float, default=0.0, help="hip center angle before axis correction, rad")
    parser.add_argument("--speed", type=float, default=1.0, help="viewer playback speed")
    parser.add_argument("--duration", type=float, help="simulation seconds; viewer runs until closed by default")
    parser.add_argument("--headless", action="store_true", help="run without a window (default duration: 10 s)")
    args = parser.parse_args()
    for name in ("frequency", "speed", "duration"):
        value = getattr(args, name)
        if value is not None and (not np.isfinite(value) or value <= 0):
            parser.error(f"--{name} must be finite and positive")
    if not np.isfinite(args.amplitude) or args.amplitude < 0:
        parser.error("--amplitude must be finite and nonnegative")
    if not np.isfinite(args.offset):
        parser.error("--offset must be finite")
    if args.headless and args.duration is None:
        args.duration = 10.0
    return args


def hip_targets(t, amplitude=0.18, frequency=3.0, offset=0.0):
    """Return URDF joint angles, ramping into the diagonal sinusoidal pattern."""
    gait_time = max(0.0, t - SETTLE_TIME)
    u = min(gait_time / RAMP_TIME, 1.0)
    envelope = u * u * (3 - 2 * u)
    return HIP_SIGNS * (
        offset + envelope * amplitude * np.sin(2 * np.pi * frequency * gait_time + PHASES)
    )


def validate_policy(model, args):
    """Check the entire waveform fits the hip limits and return actuator IDs."""
    ids = np.array([model.actuator(f"Leg_{i}_hip_motor").id for i in range(1, 5)])
    centers = HIP_SIGNS * args.offset
    for i, actuator_id in enumerate(ids):
        joint_id = model.actuator_trnid[actuator_id, 0]
        if model.joint(joint_id).name != f"Leg_{i + 1}_Hip":
            raise ValueError("Expected one actuator per hip")
        for bounds in (model.jnt_range[joint_id], model.actuator_ctrlrange[actuator_id]):
            if centers[i] - args.amplitude < bounds[0] or centers[i] + args.amplitude > bounds[1]:
                raise ValueError(f"Leg {i + 1}: offset +/- amplitude exceeds limits {bounds}")
    return ids


def run(model, data, args, actuator_ids):
    """Execute the same policy in headless mode or an interactive viewer."""
    controls = {"paused": False, "reset": False, "close": False}

    def on_key(key):
        """Queue viewer controls without changing simulation state in its thread."""
        if key == ord(" "):
            controls["paused"] = not controls["paused"]
        elif key == ord("R"):
            controls["reset"] = True
        elif key == 256:  # GLFW_KEY_ESCAPE
            controls["close"] = True

    base = model.body("base_link").id
    keyframe = model.key("stand").id

    def reset():
        """Restore the standing pose and restart the policy clock."""
        mujoco.mj_resetDataKeyframe(model, data, keyframe)
        data.ctrl[actuator_ids] = hip_targets(0, args.amplitude, args.frequency, args.offset)
        mujoco.mj_forward(model, data)

    reset()
    initial_com = data.subtree_com[base].copy()
    minimum_height = initial_com[2]
    maximum_tilt = 0.0
    if args.headless:
        context = nullcontext(None)
    else:
        from mujoco import viewer as mj_viewer
        context = mj_viewer.launch_passive(
            model, data, key_callback=on_key, show_left_ui=False, show_right_ui=False,
        )
    with context as viewer:
        if viewer is not None:
            with viewer.lock():
                viewer.cam.distance = 1.1
                viewer.cam.azimuth, viewer.cam.elevation = 130, -20
            print("Viewer running: Space = pause/resume, R = restart, Esc = close.", flush=True)
        wall_start, sim_start = time.monotonic(), data.time
        batch = 100 if viewer is None else max(1, round(args.speed / (60 * model.opt.timestep)))
        while not controls["close"] and (viewer is None or viewer.is_running()):
            with viewer.lock() if viewer is not None else nullcontext():
                if controls["reset"]:
                    reset()
                    initial_com = data.subtree_com[base].copy()
                    minimum_height, maximum_tilt = initial_com[2], 0.0
                    controls["reset"] = False
                    wall_start, sim_start = time.monotonic(), data.time
                if not controls["paused"]:
                    for _ in range(batch):
                        if args.duration is not None and data.time >= args.duration:
                            break
                        data.ctrl[actuator_ids] = hip_targets(
                            data.time, args.amplitude, args.frequency, args.offset,
                        )
                        mujoco.mj_step(model, data)
                    if any(w.number for w in data.warning) or not (
                        np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()
                    ):
                        raise RuntimeError(f"Simulation became unstable at {data.time:.3f} s")
                    mujoco.mj_forward(model, data)
                    minimum_height = min(minimum_height, data.subtree_com[base, 2])
                    tilt = np.degrees(np.arccos(np.clip(data.xmat[base, 8], -1, 1)))
                    maximum_tilt = max(maximum_tilt, tilt)
                if viewer is not None:
                    viewer.cam.lookat[:] = data.subtree_com[base]
            if viewer is not None:
                phase = "settling" if data.time < SETTLE_TIME else (
                    "ramping" if data.time < SETTLE_TIME + RAMP_TIME else "trot"
                )
                viewer.set_texts((None, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                 f"Sinusoidal trot | {phase} | t={data.time:.1f} s\n"
                                 f"A={args.amplitude:.2f} rad, f={args.frequency:.2f} Hz\n"
                                 "Diagonals: 1+3 / 2+4 | passive knees\n"
                                 "Space: pause/resume | R: restart",
                                 "PAUSED" if controls["paused"] else ""))
                viewer.sync()
                if controls["paused"]:
                    wall_start, sim_start = time.monotonic(), data.time
                    time.sleep(1 / 60)
                else:
                    time.sleep(max(0, wall_start + (data.time - sim_start) / args.speed - time.monotonic()))
            if args.duration is not None and data.time >= args.duration:
                break
    displacement = data.subtree_com[base] - initial_com
    print(f"Simulated {data.time:.2f} s; COM displacement {displacement.round(4)} m; "
          f"minimum COM height {minimum_height:.3f} m; maximum body tilt {maximum_tilt:.1f} deg.")


def main():
    """Load the verified robot and execute the baseline hip policy."""
    args = parse_args()
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    actuator_ids = validate_policy(model, args)
    data = mujoco.MjData(model)
    print(f"Trot: amplitude={args.amplitude:.3f} rad, frequency={args.frequency:.3f} Hz, "
          f"offset={args.offset:.3f} rad; settle={SETTLE_TIME:g} s, ramp={RAMP_TIME:g} s.", flush=True)
    run(model, data, args, actuator_ids)


if __name__ == "__main__":
    main()
