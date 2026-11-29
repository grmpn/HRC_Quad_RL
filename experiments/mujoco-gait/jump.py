"""Move rear hips slowly CW, rotate front hips CW, then release rear motor torque.

Directions are seen from +y, with the CAD nose (-x) pointing right and z up.
"""

import argparse
from contextlib import nullcontext
from pathlib import Path
import time

import mujoco
import numpy as np


SCENE = Path(__file__).with_name("scene.xml")
REAR = np.array([0, 3])  # Legs 1 and 4, at the high-x end of the chassis.
FRONT = np.array([1, 2])  # Legs 2 and 3, nearest the nose.
FRONT_CW = np.array([1, -1])  # Hip 2's axis is reversed.
KP, KD = 30.0, 1.0
SETTLE_TIME, OBSERVE_TIME = 1.0, 2.0
REAR_TOLERANCE, FRONT_TOLERANCE = np.deg2rad([2, 5])


def load_model():
    """Use unit-gain torque motors without modifying the shared MJCF."""
    spec = mujoco.MjSpec.from_file(str(SCENE))
    for actuator in spec.actuators:
        bounds = actuator.forcerange.copy()
        actuator.set_to_motor()
        actuator.ctrlrange = bounds
        actuator.ctrllimited = True
    return spec.compile()


class JumpController:
    """Gate each jump phase on measured hip angles, with explicit timeouts."""

    def __init__(self, model, rear_torque=2.0, front_angle=np.deg2rad(15),
                 front_time=0.35, timeout=4.0, rear_angle=np.deg2rad(30), rear_time=2.0):
        self.actuators = np.array([model.actuator(f"Leg_{i}_hip_motor").id for i in range(1, 5)])
        joints = np.array([model.joint(f"Leg_{i}_Hip").id for i in range(1, 5)])
        self.qpos = model.jnt_qposadr[joints]
        self.dofs = model.jnt_dofadr[joints]
        self.bounds = model.actuator_ctrlrange[self.actuators].copy()
        self.rear_target = np.full(2, -rear_angle)
        self.rear_time = rear_time
        self.front_target = FRONT_CW * front_angle
        if np.any(self.rear_target < model.jnt_range[joints[REAR], 0]) or np.any(
            self.rear_target > model.jnt_range[joints[REAR], 1]
        ):
            raise ValueError("Rear CW angle exceeds the URDF hip limits")
        if np.any(self.front_target < model.jnt_range[joints[FRONT], 0]) or np.any(
            self.front_target > model.jnt_range[joints[FRONT], 1]
        ):
            raise ValueError("Front CW angle exceeds the URDF hip limits")
        if np.any(rear_torque > self.bounds[REAR, 1]) or np.any(-rear_torque < self.bounds[REAR, 0]):
            raise ValueError("Rear torque exceeds the model's motor effort limit")
        self.rear_torque, self.front_time, self.timeout = rear_torque, front_time, timeout
        self.reset()

    def reset(self):
        """Restart the phase machine without changing joint state."""
        self.phase, self.phase_start = "settle", 0.0
        self.at_target_since = None
        self.rear_start = np.zeros(2)
        self.front_start = np.zeros(2)
        self.events = [(0.0, "settle")]

    @property
    def finished(self):
        return self.phase in ("done", "aborted")

    def transition(self, phase, data):
        """Record a phase change for the viewer and experiment summary."""
        self.phase, self.phase_start = phase, data.time
        self.events.append((data.time, phase))
        print(f"{data.time:.3f} s: {phase}; hips {np.degrees(data.qpos[self.qpos]).round(1)} deg", flush=True)

    def command(self, data):
        """Return four hip torques in N*m; rear motors are exactly zero on release."""
        q, velocity = data.qpos[self.qpos], data.qvel[self.dofs]
        elapsed = data.time - self.phase_start
        if self.phase == "settle" and elapsed >= SETTLE_TIME:
            self.rear_start = q[REAR].copy()
            self.transition("load_rear", data)
        elif self.phase == "load_rear":
            if elapsed >= self.rear_time and np.all(np.abs(q[REAR] - self.rear_target) <= REAR_TOLERANCE):
                if self.at_target_since is None:
                    self.at_target_since = data.time
                if data.time - self.at_target_since >= 0.05:
                    self.front_start = q[FRONT].copy()
                    self.transition("rotate_front", data)
            else:
                self.at_target_since = None
            if self.phase == "load_rear" and elapsed >= self.timeout:
                self.transition("aborted", data)
                print("Rear hips did not both reach their CW targets.", flush=True)
        elif self.phase == "rotate_front":
            if elapsed >= self.front_time and np.all(np.abs(q[FRONT] - self.front_target) <= FRONT_TOLERANCE):
                self.transition("release_rear", data)
            elif elapsed >= self.timeout:
                self.transition("aborted", data)
                print("Front hips did not reach their CW targets.", flush=True)
        elif self.phase == "release_rear" and elapsed >= OBSERVE_TIME:
            self.transition("done", data)

        if self.phase == "aborted":
            return np.zeros(4)
        target = np.zeros(4)
        if self.phase == "load_rear":
            u = min((data.time - self.phase_start) / self.rear_time, 1.0)
            target[REAR] = self.rear_start + u * u * (3 - 2 * u) * (self.rear_target - self.rear_start)
        if self.phase == "rotate_front":
            target[REAR] = self.rear_target
            u = min((data.time - self.phase_start) / self.front_time, 1.0)
            target[FRONT] = self.front_start + u * u * (3 - 2 * u) * (self.front_target - self.front_start)
        elif self.phase in ("release_rear", "done"):
            target[FRONT] = self.front_target
        torque = KP * (target - q) - KD * velocity
        if self.phase in ("load_rear", "rotate_front"):
            torque[REAR] = np.clip(torque[REAR], -self.rear_torque, self.rear_torque)
        elif self.phase in ("release_rear", "done"):
            torque[REAR] = 0.0
        return np.clip(torque, self.bounds[:, 0], self.bounds[:, 1])


def summarize(rows, controller, timestep):
    """Distinguish forward takeoff from sliding, tipping, or a failed sequence."""
    released = [r for r in rows if r[1] == "release_rear"]
    if not released:
        print(f"Result: {controller.phase}; rear release was not reached.", flush=True)
        return
    longest, airtime, forward_takeoff = 0.0, 0.0, False
    was_grounded = released[0][4]
    forward_at_takeoff = False
    for row in released:
        if row[4]:
            airtime, was_grounded = 0.0, True
        else:
            if airtime == 0:
                forward_at_takeoff = was_grounded and row[3][0] < -0.05 and row[3][2] > 0.05
            airtime += timestep
            longest = max(longest, airtime)
            forward_takeoff |= forward_at_takeoff and airtime >= 0.01
    delta = released[-1][2] - released[0][2]
    print(f"Post-release forward displacement: {-delta[0]:.3f} m (-x is forward)")
    print(f"Peak COM rise after release: {max(r[2][2] for r in released) - released[0][2][2]:.3f} m")
    print(f"Longest time without any ground contact: {longest:.3f} s")
    print(f"Maximum rear actuator torque after release: {max(r[5] for r in released):.6f} N*m")
    print(f"Forward upward takeoff: {'yes' if forward_takeoff else 'no'}", flush=True)


def run(model, data, controller, headless=False, speed=1.0):
    """Run one attempt, leaving its final pose visible until restart or close."""
    controls = {"paused": False, "reset": False, "close": False}

    def on_key(key):
        """Queue UI actions for the simulation thread."""
        if key == ord(" "):
            controls["paused"] = not controls["paused"]
        elif key == ord("R"):
            controls["reset"] = True
        elif key == 256:
            controls["close"] = True

    def reset():
        """Restore the standing pose and phase state."""
        mujoco.mj_resetDataKeyframe(model, data, model.key("stand").id)
        controller.reset()
        mujoco.mj_forward(model, data)

    reset()
    base, floor = model.body("base_link").id, model.geom("floor").id
    rows, reported = [], False
    if headless:
        context = nullcontext(None)
    else:
        from mujoco import viewer as mj_viewer
        context = mj_viewer.launch_passive(model, data, key_callback=on_key,
                                         show_left_ui=False, show_right_ui=False)
    with context as viewer:
        if viewer is not None:
            with viewer.lock():
                viewer.cam.azimuth, viewer.cam.elevation, viewer.cam.distance = 270, -15, 1.1
            print(f"Viewer running at {speed:g}x: Space pauses, R restarts, Esc closes.", flush=True)
        wall_start, sim_start = time.monotonic(), data.time
        batch = 100 if headless else max(1, round(speed / (60 * model.opt.timestep)))
        while not controls["close"] and (viewer is None or viewer.is_running()):
            with viewer.lock() if viewer is not None else nullcontext():
                if controls["reset"]:
                    reset()
                    rows, reported = [], False
                    controls["reset"], controls["paused"] = False, False
                    wall_start, sim_start = time.monotonic(), data.time
                if not controls["paused"] and not controller.finished:
                    for _ in range(batch):
                        data.ctrl[controller.actuators] = controller.command(data)
                        mujoco.mj_forward(model, data)
                        if controller.finished:
                            break
                        mujoco.mj_subtreeVel(model, data)
                        rear_force = float(np.max(np.abs(data.actuator_force[controller.actuators[REAR]])))
                        if controller.phase == "release_rear" and rear_force > 1e-12:
                            raise RuntimeError("Rear motor torque remained after release")
                        rows.append((data.time, controller.phase, data.subtree_com[base].copy(),
                                     data.subtree_linvel[base].copy(),
                                     any(floor in (c.geom1, c.geom2) for c in data.contact), rear_force))
                        mujoco.mj_step(model, data)
                    if any(w.number for w in data.warning) or not (
                        np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()
                    ):
                        raise RuntimeError(f"Simulation became unstable at {data.time:.3f} s")
                    mujoco.mj_forward(model, data)
                if viewer is not None:
                    viewer.cam.lookat[:] = data.subtree_com[base]
            if controller.finished and not reported:
                summarize(rows, controller, model.opt.timestep)
                reported = True
            if headless and controller.finished:
                break
            if viewer is not None:
                hips = np.degrees(data.qpos[controller.qpos]).round(1)
                viewer.set_texts((None, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                 f"Jump attempt | {controller.phase} | t={data.time:.2f} s | {speed:g}x\n"
                                 f"Rear 1/4: CW {abs(np.degrees(controller.rear_target[0])):.0f} deg over {controller.rear_time:g} s\n"
                                 f"Rear torque cap: {controller.rear_torque:g} N*m -> zero on release\n"
                                 f"Front 2/3: CW {abs(np.degrees(controller.front_target[0])):.0f} deg\n"
                                 f"Hip angles 1/2/3/4: {hips}\n"
                                 f"Rear motor torques: {data.actuator_force[controller.actuators[REAR]].round(2)} N*m\n"
                                 "Space: pause/resume | R: restart | nose-right side view",
                                 "PAUSED" if controls["paused"] else ""))
                viewer.sync()
                if controls["paused"] or controller.finished:
                    wall_start, sim_start = time.monotonic(), data.time
                    time.sleep(1 / 60)
                else:
                    time.sleep(max(0, wall_start + (data.time - sim_start) / speed - time.monotonic()))
    return rows


def main():
    """Choose initial jump parameters and open the full-speed viewer."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rear-torque", type=float, default=2.0, help="rear torque magnitude cap, N*m")
    parser.add_argument("--rear-angle", type=float, default=30.0, help="CW rear rotation from zero, degrees")
    parser.add_argument("--rear-time", type=float, default=2.0, help="rear target ramp duration, seconds")
    parser.add_argument("--front-angle", type=float, default=15.0, help="CW front rotation from zero, degrees")
    parser.add_argument("--front-time", type=float, default=0.35, help="front target ramp duration, seconds")
    parser.add_argument("--timeout", type=float, default=4.0, help="timeout per motion phase, seconds")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    for name in ("rear_torque", "rear_angle", "rear_time", "front_angle", "front_time", "timeout", "speed"):
        if not np.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be finite and positive")
    model = load_model()
    controller = JumpController(model, args.rear_torque, np.deg2rad(args.front_angle),
                                args.front_time, args.timeout,
                                rear_angle=np.deg2rad(args.rear_angle), rear_time=args.rear_time)
    run(model, mujoco.MjData(model), controller, args.headless, args.speed)


if __name__ == "__main__":
    main()
