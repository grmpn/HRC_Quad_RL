"""Drop / step test for the rail-mounted leg with a spring-loaded passive knee.

Run from anywhere (leg.xml must be next to this file):
    pip install mujoco
    python leg_test.py                  # interactive viewer, drop test
    python leg_test.py --speed 0.1      # 10x slow motion
    python leg_test.py --mode step      # drop, settle, then the hip does a stepping swing
    python leg_test.py --headless --plot   # no window; prints a table + saves leg_test_results.png

Modes
  drop : the rig is released a little above the floor with the hip held at 0. Shows the leg landing,
         the knee flexing against the spring, the knee stops, and the rebound.
  step : same, then after SETTLE_TIME the hip target follows a sine (STEP_AMP, STEP_FREQ).

Joint sign convention (same as the URDF): hip + = clockwise seen from assembly +z,
knee + = counter-clockwise seen from +z (flexion), rail + = up.
"""
import argparse
import math
import os
import time
import xml.etree.ElementTree as ET

import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------
# Extension spring (McMaster 3630N382)
# Free length = the tendon length at the assembly pose (81.4 mm), computed from the model.
# The spring does nothing until pulled harder than its initial tension, then follows its rate.
# ---------------------------------------------------------------------------
LBF = 4.448222                       # N per lbf
SPRING_RATE = 1.1 * LBF * 1000       # N/m   (1.1 lbf/mm)
SPRING_INIT_TENSION = 13.87 * LBF    # N     "Minimum load" = 61.7 N
SPRING_MAX_LOAD = 65.87 * LBF        # N     "Maximum load" = 293 N
SPRING_MAX_LENGTH = 0.1464           # m     extended length at max load (only used for warnings)

# ---------------------------------------------------------------------------
# Test settings
# ---------------------------------------------------------------------------
DROP_HEIGHT = 0.50           # m, ball bottom above the floor at release
SETTLE_TIME = 0.50            # s, hip held at 0 before stepping starts (step mode)
STEP_AMP = 0.30              # rad, hip swing each way
STEP_FREQ = 1.0              # Hz


def load_model():
    """Load leg.xml. If the STL meshes are not found, fall back to stick-figure visuals
    (the physics does not use the meshes, so results are identical)."""
    path = os.path.join(HERE, "leg.xml")
    root = ET.parse(path).getroot()
    comp = root.find("compiler")
    meshdir = comp.get("meshdir", "") if comp is not None else ""
    missing = [m.get("file") for m in root.iter("mesh")
               if not os.path.isfile(os.path.join(HERE, meshdir, m.get("file")))]
    if not missing:
        return mujoco.MjModel.from_xml_path(path)

    print(f"[info] STL meshes not found in {os.path.normpath(os.path.join(HERE, meshdir))} "
          f"({', '.join(missing)}); using stick-figure visuals.")
    asset = root.find("asset")
    if asset is not None:
        root.remove(asset)
    for parent in list(root.iter()):
        for child in list(parent):
            if child.tag == "geom" and child.get("mesh"):
                parent.remove(child)
    for body in root.iter("body"):
        if body.get("name") == "quad":
            ET.SubElement(body, "geom", {"class": "visual", "type": "capsule", "size": "0.006",
                                         "fromto": "0 0 0.006  0 -0.125 0.006"})
        if body.get("name") == "shin":
            ET.SubElement(body, "geom", {"class": "visual", "type": "capsule", "size": "0.006",
                                         "fromto": "0 0 0.006  0.05 -0.1166 0.004"})
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def apply_spring(model):
    """Write the SPRING_* constants into the tendon. A tendon spring is linear, so the initial
    tension is folded into a shorter 'virtual' rest length: F = k * (L - L_virtual).
    Returns (tendon id, free length, virtual length)."""
    tid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TENDON, "spring")
    d = mujoco.MjData(model)
    mujoco.mj_forward(model, d)                      # all joints at 0 = the assembly pose
    free_length = d.ten_length[tid]
    l_virtual = free_length - SPRING_INIT_TENSION / SPRING_RATE
    model.tendon_stiffness[tid] = SPRING_RATE
    model.tendon_lengthspring[tid, :] = l_virtual
    return tid, free_length, l_virtual


def spring_force(length, l_virtual):
    """Spring force (N) as the simulation applies it."""
    return max(0.0, SPRING_RATE * (length - l_virtual))


def foot_normal_force(model, data, foot_gid):
    f6 = np.zeros(6)
    total = 0.0
    for i in range(data.ncon):
        c = data.contact[i]
        if foot_gid in (c.geom1, c.geom2):
            mujoco.mj_contactForce(model, data, i, f6)
            total += f6[0]
    return total


def finite_diff(model, data, dof_qadr, fn, eps=1e-5):
    """d fn / d q for one joint, using a scratch MjData."""
    d = mujoco.MjData(model)
    out = []
    for s in (+1.0, -1.0):
        d.qpos[:] = data.qpos
        d.qpos[dof_qadr] += s * eps
        mujoco.mj_kinematics(model, d)
        mujoco.mj_tendon(model, d)
        out.append(fn(d))
    return (out[0] - out[1]) / (2 * eps)


def hip_target(mode, t):
    if mode == "drop" or t < SETTLE_TIME:
        return 0.0
    ramp = min(1.0, (t - SETTLE_TIME) / 1.0)  # ease in over 1 s
    return ramp * STEP_AMP * math.sin(2 * math.pi * STEP_FREQ * (t - SETTLE_TIME))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["drop", "step"], default="drop")
    ap.add_argument("--speed", type=float, default=1.0,
                    help="viewer playback speed as a fraction of real time (0.1 = 10x slow motion)")
    ap.add_argument("--delay", type=float, default=2.0,
                    help="seconds to show the leg at rest in the viewer before the drop starts")
    ap.add_argument("--headless", action="store_true", help="no viewer; run --duration seconds")
    ap.add_argument("--duration", type=float, default=8.0, help="headless run length (s)")
    ap.add_argument("--plot", action="store_true", help="save leg_test_results.png")
    args = ap.parse_args()

    model = load_model()
    tid, free_length, l_virtual = apply_spring(model)
    data = mujoco.MjData(model)

    jid = lambda n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)
    q_rail = model.jnt_qposadr[jid("rail")]
    q_hip = model.jnt_qposadr[jid("hip")]
    q_knee = model.jnt_qposadr[jid("knee")]
    foot = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "foot")
    motor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "motor")
    radius = model.geom_size[foot][0]

    # Release the rig with the ball bottom DROP_HEIGHT above the floor.
    mujoco.mj_forward(model, data)
    data.qpos[q_rail] += DROP_HEIGHT - (data.geom_xpos[foot][2] - radius)
    mujoco.mj_forward(model, data)

    # ---- Spring sanity check at the assembly pose (knee on its lower stop) ----
    length0 = data.ten_length[tid]
    f_spring = spring_force(length0, l_virtual)
    arm = finite_diff(model, data, q_knee, lambda d: d.ten_length[tid])            # dL/dq_knee (m)
    dz = finite_diff(model, data, q_knee, lambda d: d.geom_xpos[foot][2])          # d foot_z/dq_knee (m)
    weight = model.body_subtreemass[motor] * 9.81
    f_break = f_spring * arm / dz if dz > 1e-6 else float("nan")
    print("=== Spring check at the assembly pose ===")
    print(f"  spring length {length0*1000:.1f} mm   free length {free_length*1000:.1f} mm   "
          f"initial tension {SPRING_INIT_TENSION:.1f} N   rate {SPRING_RATE/1000:.2f} N/mm")
    print(f"  spring force {f_spring:.1f} N, knee moment arm {arm*1000:.1f} mm")
    print(f"  vertical foot load that just starts to flex the knee: {f_break:.1f} N")
    print(f"  static weight on the foot (all mass on the rail): {weight:.1f} N")
    if f_break < weight:
        print("  -> the knee will already sag under static weight; raise initial tension / rate, or "
              "the spring is too weak for this load.")
    else:
        print("  -> knee stays on its stop under static weight; only impact / hip-driven loads flex it.")
    print(f"  knee stop range: {model.jnt_range[jid('knee')].round(3)} rad\n")

    log = []
    n_step = 0
    log_every = max(1, round(0.01 / model.opt.timestep))
    frame_steps = max(1, round(1 / 60 / model.opt.timestep))

    def step_once():
        nonlocal n_step
        data.ctrl[0] = hip_target(args.mode, data.time)
        mujoco.mj_step(model, data)
        n_step += 1
        if n_step % log_every == 0:  # log at 100 Hz
            L = data.ten_length[tid]
            log.append((data.time, data.qpos[q_rail], data.qpos[q_hip], data.qpos[q_knee], L,
                        spring_force(L, l_virtual), foot_normal_force(model, data, foot),
                        data.ctrl[0]))

    if args.headless:
        while data.time < args.duration:
            step_once()
    else:
        from mujoco import viewer as mj_viewer   # not "import mujoco.viewer": that would rebind `mujoco` locally
        with mj_viewer.launch_passive(model, data) as viewer:
            viewer.cam.azimuth, viewer.cam.elevation = 90, -5
            viewer.cam.distance, viewer.cam.lookat[:] = 0.9, [0.0, 0.0, 0.15]
            t_wait = time.time()
            while viewer.is_running() and time.time() - t_wait < args.delay:
                viewer.sync()                       # leg sits still at the release height
                time.sleep(0.02)
            wall0 = time.time()
            while viewer.is_running():
                for _ in range(frame_steps):
                    step_once()
                viewer.sync()
                ahead = data.time / args.speed - (time.time() - wall0)   # pace the sim to wall-clock time
                if ahead > 0:
                    time.sleep(ahead)

    if not log:
        return
    a = np.array(log)
    t, rail, hip, knee, L, Fs, Ff, cmd = a.T
    if args.headless:
        print("   t(s)  hip_z(m)  hip(rad)  knee(rad)  spring(mm)  spring(N)  foot(N)")
        for row in a[:: max(1, int(0.25 / 0.01))]:
            print(f"  {row[0]:5.2f}  {row[1]+0.30:7.4f}  {row[2]:8.3f}  {row[3]:9.3f}  "
                  f"{row[4]*1000:9.1f}  {row[5]:9.1f}  {row[6]:7.1f}")
    lo, hi = model.jnt_range[jid("knee")]
    print("\n=== Summary ===")
    print(f"  knee flexed at most {math.degrees(knee.max()):.1f} deg; spring extended at most "
          f"{(L.max()-free_length)*1000:.1f} mm beyond free length")
    print(f"  knee angle: min {knee.min():.3f}  max {knee.max():.3f} rad (stops at {lo:.2f} / {hi:.2f})")
    print(f"  hit upper stop: {knee.max() >= hi - 0.01}   left lower stop: {knee.max() > lo + 0.01}")
    print(f"  spring length: {L.min()*1000:.1f} to {L.max()*1000:.1f} mm "
          f"(limit ~{SPRING_MAX_LENGTH*1000:.0f} mm)")
    print(f"  spring force:  {Fs.min():.1f} to {Fs.max():.1f} N (max load {SPRING_MAX_LOAD:.0f} N)")
    if L.min() < free_length - 1e-4:
        print("  WARNING: spring went shorter than its free length (real spring would be slack).")
    if L.max() > SPRING_MAX_LENGTH or Fs.max() > SPRING_MAX_LOAD:
        print("  WARNING: spring exceeded its max length / load.")
    print(f"  peak foot force: {Ff.max():.1f} N   peak hip command: {np.abs(cmd).max():.2f} rad")

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
        ax[0].plot(t, rail + 0.30, label="hip height (m)")
        ax[0].set_ylabel("m"); ax[0].legend()
        ax[1].plot(t, knee, label="knee (rad)"); ax[1].plot(t, hip, label="hip (rad)")
        ax[1].axhline(lo, color="r", ls=":"); ax[1].axhline(hi, color="r", ls=":")
        ax[1].set_ylabel("rad"); ax[1].legend()
        ax[2].plot(t, Fs, label="spring force (N)"); ax[2].plot(t, Ff, label="foot normal force (N)")
        ax[2].set_ylabel("N"); ax[2].set_xlabel("time (s)"); ax[2].legend()
        out = os.path.join(HERE, "leg_test_results.png")
        fig.tight_layout(); fig.savefig(out, dpi=120)
        print(f"  saved {out}")


if __name__ == "__main__":
    main()
