# MuJoCo gait prototype

Verify the robot model and prototype hip-driven gaits in MuJoCo before moving
to Gazebo / ROS 2. This model starts from the `explore` branch's
`experiments/mujoco` converter and scene, using the current full-body URDF at
`sim_ws/src/body_full_assembly/urdf/body_full_assembly.urdf`.

From the repository root:

```bash
.venv/bin/python experiments/mujoco-gait/convert.py
.venv/bin/python experiments/mujoco-rl/stand.py --view
```

Default conversion generates `quadruped-hardware.xml`, `scene-hardware.xml`,
and the gitignored chassis OBJ in `assets/`. It preserves `quadruped.xml` and
`scene.xml` byte-for-byte for historical checkpoints. `--variant legacy`
explicitly regenerates the historical model. Other meshes come from the shared
CAD directory. The pinned environment includes Python 3.12, MuJoCo 4.0.0,
NumPy, and trimesh (used for exact ball-to-cup mesh distance).

The hardware model adopts 3.7 kg excluding balls, plus four solid 50 g balls
of diameter 1.75 in (44.45 mm), for 3.9 kg total. Existing link masses/inertias
are scaled proportionally before combining each ball with its shin. Balls are
lowered approximately 12.46 mm to first contact with the CAD cups; their mass,
COM contribution, and solid-sphere inertia are included explicitly. The inherited
spring and contact settings are unchanged. See the [standing measurements and
mass assumptions](../mujoco-rl/README.md#hardware-mass-and-feet-update-2026-12-06).

The gait/jump scripts and historical results below still use `scene.xml`.

## Sinusoidal trot baseline

Run the policy with the live viewer, or execute it headlessly:

```bash
.venv/bin/python experiments/mujoco-gait/trot.py
.venv/bin/python experiments/mujoco-gait/trot.py --headless --duration 20
```

The hips follow `theta_des[i] = theta0[i] + A[i] * sin(2*pi*f*t + phi[i])`.
The defaults use zero offsets, 0.18 rad (10.3 degree) swing amplitude, and
3.0 Hz frequency. Legs 1/3 and 2/4 are diagonal pairs, half a cycle apart.
In URDF joint coordinates the parameters are:

| Leg | theta0 (rad) | A (rad) | phi (rad) |
| --- | --- | --- | --- |
| 1 | 0 | +0.18 | 0 |
| 2 | 0 | -0.18 | pi |
| 3 | 0 | +0.18 | 0 |
| 4 | 0 | +0.18 | pi |

Leg 2's negative amplitude corrects its reversed hip axis, so its physical
motion matches leg 4. Gait time starts after 1 second of settling; a 1-second
cubic smoothstep ramps the amplitude up before the steady sinusoidal policy.
The knees remain passive. Masses, springs, actuator gains, and joint limits
are unchanged.

Use `--amplitude`, `--frequency`, and `--offset` to change the common gait
parameters. Offset and amplitude are corrected for the joint-axis signs.
The runner rejects waveforms whose extrema exceed any hip or actuator target
range. `--speed` changes only viewer playback, not the simulated gait frequency.
`--duration` optionally limits simulation time; otherwise the viewer runs until
closed, and headless mode runs for 10 seconds.

The [passive MuJoCo viewer](https://mujoco.readthedocs.io/en/stable/python.html#passive-viewer)
follows the robot and shows the active policy parameters. Space pauses/resumes,
R restarts from the standing keyframe, and Esc closes the window. The policy
continues to set hip targets; use its arguments to change the commanded motion.

The current 0.18 rad / 3.0 Hz settings increase amplitude by 50% and double
frequency to investigate the observed foot sliding. A 20-second headless trial
completed without numerical warnings but tipped over (96.6 degree maximum
body tilt, 0.079 m minimum COM height). These are experimental settings, not
an improved stable gait.

The earlier 0.12 rad / 1.5 Hz baseline stayed upright for 60 simulated seconds
without numerical warnings,
moved its COM about 1.84 m in +x, and reached 3.6 degrees of body tilt. Hip
tracking RMS errors were 2.8–4.1 degrees. Feet 1/4 contacted the floor about
99% of the time, versus 52% for feet 2/3, so the resulting contacts are not
yet a clean alternating diagonal trot. A larger 0.20 rad swing at 1.5 Hz
tipped over. This is an open-loop hip-phase baseline, without balance feedback.

## Rear-load / front-rotate / rear-release jump attempt

```bash
.venv/bin/python experiments/mujoco-gait/jump.py
.venv/bin/python experiments/mujoco-gait/jump.py --headless
```

Playback defaults to full speed (`--speed 1`). Space pauses, R restarts the
attempt, and Esc closes the viewer. The viewer holds the final pose after
completion or a timeout so the result remains available to inspect.

CW and CCW mean a side view with the nose pointing right and feet down,
viewing from robot +y. The CAD nose is at the low-x end: front hips are
legs 2/3, rear hips are legs 1/4, and forward displacement is along -x.
The viewer opens from this side. This controller runs the following sequence:

1. Hold all hips near zero for 1 second to settle.
2. Move rear hips 1/4 CW toward -30 degrees over a 2-second smoothstep ramp,
   while holding the front hips. Rear PD torque is capped at ±2 N·m, allowing
   braking near the target. Wait until the ramp completes and **both** rear
   angles stay within 2 degrees of the target continuously for 50 ms.
3. Hold the rear -30 degree targets and rotate front hips CW toward +15 degrees on hip 2
   and -15 degrees on hip 3. The target ramps over 0.35 s. Wait until both
   front angles are within 5 degrees of their targets before releasing.
4. Set both rear motor torques to exactly zero, continue holding the front
   targets, and observe for 2 seconds. Passive damping and springs remain active.

Each movement phase times out after 4 seconds if its measured pose is not
reached; a timeout stops the attempt and zeros all motor commands. Tune
`--rear-torque` (rear torque magnitude cap in N·m), `--rear-angle` (CW degrees),
`--rear-time`, `--front-angle` (CW degrees), `--front-time`, and `--timeout`
to change the experiment. Commands stay within the existing 10 N·m effort
limits, and all angle targets must stay inside the URDF position limits.

`jump.py` converts the four hip actuators to unit-gain torque motors only in
memory. The shared MJCF and trot servos are unchanged. Software PD with the
existing gains (kp=30, kd=1) holds the hips where needed. Zeroing the rear
commands on release therefore removes all rear actuator torque, including
servo damping; it does not command a return to the zero-angle pose.

The earlier +2 N·m CCW rear-loading attempt reached the rear limits at 1.139 s, began front
rotation, and released the rear torque at 2.525 s. Rear actuator torque was
exactly zero after release. It produced no ground-free interval or forward
upward takeoff: peak post-release COM rise was about 2 mm, and forward
displacement was about -2 mm. That attempt did not demonstrate a jump. The
current CW rear target and slower ramp replace that fixed-torque loading phase.

Earlier trials with 3 N·m rear torque and 30 or 10 degree front targets timed
out during front rotation. The jump check counts contact by any robot geometry,
not just the foot balls, and requires upward and forward COM velocity at
takeoff plus at least 10 ms without ground contact.

## Joint limits and actuation

The URDF supplies all eight joint position limits and axes. The converter
preserves their full numeric precision in MJCF and uses the same hip ranges
for servo targets. Limits in degrees are:

| Leg | Hip | Knee |
| --- | --- | --- |
| 1 | -90 to +60 | 0 to +45 |
| 2 | -60 to +90 | 0 to +45 |
| 3 | -90 to +60 | -45 to 0 |
| 4 | -90 to +60 | -45 to 0 |

Only the four hips have actuators. The knees remain passive and spring-coupled.
Hip position targets are in radians, ordered legs 1–4; gains are 30 N·m/rad
and 1 N·m·s/rad, with the URDF's current 10 N·m effort limit. The URDF's
5 rad/s velocity limit is not enforced by this converter. MuJoCo position
limits are [solver constraints](https://mujoco.readthedocs.io/en/stable/modeling.html#constraint-model),
so small penetration under load is possible.
The `stand` keyframe sets zero hip targets with the feet 20 mm above the floor.

Validation: all compiled joint ranges and axes, hip target ranges, and link
masses match the current URDF exactly. Both stops of every hinge activate
restoring constraint forces when tested with other forces disabled. A 2-second
headless standing run completes without MuJoCo warnings or non-finite state.

## Foot-ground friction

The floor and all four foot balls use `friction="0.9 0.005 0.0001"`:
sliding coefficient 0.9, torsional coefficient 0.005 m, and rolling coefficient
0.0001 m. The current `condim=3` activates sliding friction only. Compiled
foot-ground contacts have sliding coefficients `[0.9, 0.9]` along the two
tangent axes. With equal geom priority, MuJoCo combines coefficients using
their [element-wise maximum](https://mujoco.readthedocs.io/en/stable/modeling.html#contact-parameters),
so reducing only the floor's coefficient would not reduce foot-ground friction.

Treat 0.9 as a provisional dry rubber-on-wood modeling assumption, not a
measurement of these foot balls or a universal material constant. Rubber
compound, surface preparation, and the particular wood matter; see the
experimental study [Friction of Wood Sliding on Various Materials](https://catalog.lib.kyushu-u.ac.jp/opac_download_md/23785/p147.pdf).
The current contact law uses one sliding coefficient rather than separate
static and kinetic coefficients. Friction values have not been retuned.

## Current mass and spring assumptions

Masses are imported from the URDF: base 3.6368 kg, each thigh 0.052328 kg,
and each shin 0.049748 kg; total 4.045104 kg. No separate mass is added for
foot balls or springs.

Each knee has a spatial tendon using the existing single-leg experiment's
McMaster 3630N382 spring constants: stiffness 4893.0442 N/m, initial tension
61.69683914 N, and nominal free length 0.0814 m. The virtual rest length is
`free_length - initial_tension / stiffness`, approximately 0.0687909091 m.
The saved MJCF rounds stiffness to 4893.04 N/m and the rest length to
0.0687909 m. Tendon damping is 0.05 N·s/m and `springlength="0 0.0687909"`
sets an [elastic dead band](https://mujoco.readthedocs.io/en/stable/XMLreference.html#tendon-spatial-springlength)
below the virtual rest length. No maximum tendon
length or load is enforced.

These spring constants and attachment positions are inherited assumptions;
agreement with the real spring still needs verification. This update matches
joint position limits and reports masses and spring parameters without
retuning them.
