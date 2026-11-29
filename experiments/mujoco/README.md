# Full quadruped in MuJoCo

Uses MuJoCo's native URDF importer (`MjSpec`) on
`sim_ws/src/body_full_assembly/urdf/body_full_assembly.urdf`.
Tested with Python 3.12 and MuJoCo 4.0.0; conversion also uses NumPy.
No ROS process is needed.

From the repository root, using the existing Python environment:

```bash
.venv/bin/python experiments/mujoco/convert.py
.venv/bin/python -m mujoco.viewer --mjcf=experiments/mujoco/scene.xml
```

Run conversion once after cloning and again after URDF changes. `quadruped.xml`
is generated; edit `convert.py` for reproducible model changes. `scene.xml`
includes the robot and adds one light and a floor at z=0.
The chassis STL has 245,592 faces, exceeding MuJoCo's 200,000-face STL limit.
Conversion writes a lossless, gitignored `assets/base_link.obj`; other meshes
are referenced directly from the ROS package. No source assets are modified.

The model retains all nine URDF links, eight hinge joints, masses/inertias,
joint axes, visual geometry, and collision shapes. A free joint adds six base
DOFs. The feet start 20 mm above the floor. Four hip position servos accept
target angles in radians in `data.ctrl`, ordered legs 1–4. MuJoCo's built-in
PD law is `torque = kp * (target - angle) - kv * angular_velocity`, with
`kp=30` N·m/rad and `kv=1` N·m·s/rad from the single-leg experiment. Targets
are limited to the URDF hip ranges (±1.5708 rad), and torque is limited to
±10 N·m. Adjust `HIP_KP` and `HIP_KV` in `convert.py` and regenerate to tune.

The default zero hip targets hold the assembly stance while the passive,
spring-loaded knees settle against their stops. Opening `scene.xml` starts
this standing behavior without a Python controller. The `stand` keyframe
restores the same starting pose and zero targets, including the 20 mm foot
clearance. For Python, use `mujoco.mj_resetDataKeyframe(model, data,
model.key("stand").id)`. Viewer control sliders now set hip angles.
This is a static stance on level ground; the joint servos do not plan a pose
or provide a balance controller for disturbances or uneven terrain.

## Crouch and release baseline

```bash
.venv/bin/python experiments/mujoco/crouch_release.py --speed 0.25
.venv/bin/python experiments/mujoco/crouch_release.py --headless --csv /tmp/crouch_release.csv
```

The runner stands for 2 s, interpolates the hip targets over 1 s using cubic
smoothstep, holds for 0.3 s, then observes 2 s with all actuator forces disabled.
The default crouch targets are `[0.4, -0.4, 0.4, 0.4]` radians for legs 1–4;
the signs account for their world-space hip axes. The knees remain passive.
This interpolates joint targets, rather than prescribing body height or foot
positions. The one-shot viewer closes at the end; rerun to repeat.

Use `--crouch-angle`, `--crouch-time`, `--hold-time`, `--settle-time`, and
`--release-time` to change the attempt. Release disables MuJoCo actuation,
including the servos' velocity damping; passive joint/tendon damping and the
springs remain active. A zero position command alone would still exert torque.
The runner verifies that generalized actuator forces stay zero after release.

The summary reports whole-robot COM height, spring energy, ground contact,
and post-release torque. Upward takeoff requires at least 10 ms with **no robot
geometry** touching the floor and a COM vertical speed above 0.05 m/s when
contact is lost after release. Losing only foot contact does not count if the
chassis or leg meshes still touch. Optional CSV output also records each hip
target, hip angle, knee angle, and spring length at every physics step.

With the current model, the default motion lowers the COM by about 52 mm but
adds only 0.033 J to the knee springs (1.385 to 1.418 J). It produces no upward
takeoff; actuator torque remains zero after release. Most of the lowering
comes from hip rotation with the knees near their extension stops. This is a
baseline for investigating spring loading, not a demonstrated jumping motion.

The spring geometry and parameters come from the existing
`sim_ws/src/leg_assembly/mujoco/leg.xml` and `leg_test.py`:

- One spatial tendon per knee, with 50 mm lateral attachment offsets and an
  81.4 mm length at the assembly pose. Sites are transformed into the full
  URDF frames, including the mirrored legs' 1 mm knee offset.
- Rate 4893.0442 N/m and preload 61.6954 N. The virtual rest length is
  `0.0814 - preload / rate = 0.068791 m`. `springlength="0 rest_length"`
  makes the elastic force tension-only, with 0.05 N·s/m tendon damping.
- Provisional knee stops are `[0, 1]` rad for legs 1/2 and `[-1, 0]` for
  legs 3/4: flexion must lengthen each spring. These replace the URDF's
  placeholder knee limits. Hip limits remain as imported.

These attachments, stops, damping, and hip armature are starting assumptions
from the single-leg experiment, not measurements of the assembled robot.
The spring law approximates initial tension using a shortened rest length;
it does not model coil contact or a maximum extension stop. Total mass remains
4.045104 kg as in the URDF; no extra ball or spring mass is added.
Mesh collision uses MuJoCo's convex hulls; the chassis retains its URDF box.
Collision geoms are transparent so the viewer shows the original visual meshes.

Validation: the scene loads and renders; link masses, centers of mass, and
inertia tensors agree with the URDF within export precision. All four springs
lengthen from 81.4 to 144.2 mm over the allowed knee flexion and generate
restoring torque. A 20-second headless run with the native hip servos and
zero targets settled with all four feet on the floor without MuJoCo warnings.
Contact parameters remain provisional; these checks do not establish hardware fidelity.

Conversion options:

- [MuJoCo native URDF support](https://mujoco.readthedocs.io/en/stable/modeling.html#urdf-extensions)
  is sufficient here with mesh-path resolution and an explicit spring layer.
- [ROS 2's mujoco_ros2_control converter](https://control.ros.org/jazzy/doc/mujoco_ros2_control/mujoco_ros2_control/docs/tools.html)
  is an optional package, absent from this Jazzy installation. It is useful
  when integrating ROS controllers and robot descriptions.
- [discoverse-dev/urdf-to-mjcf](https://github.com/discoverse-dev/urdf-to-mjcf)
  provides more asset-format, mimic-joint, and actuator configuration support.
  Neither converter can recover spring parameters absent from the URDF.
- [MuJoCo tendon reference](https://mujoco.readthedocs.io/en/stable/XMLreference.html#tendon-spatial)
  describes spring stiffness, damping, and the rest-length dead band.
- [MuJoCo position servos](https://mujoco.readthedocs.io/en/stable/XMLreference.html#actuator-position)
  provide the built-in position feedback and velocity damping used here.
