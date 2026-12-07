**Recommended nominal baseline: `trot-4`.** It has the lowest mean forward RMSE
(0.0262 m/s), highest full-pattern match (54.8%), and best minimum stance recall
(68.8%) across the six moving-command tests. At +0.15 m/s, it averages +0.1419 m/s
with −0.0015 rad/s yaw; foot contact percentages are 52.6, 69.6, 65.8, and 50.9.
All four feet contribute, although missed stance contacts remain. Use its final
`latest.pkl` as the starting checkpoint for subsequent domain-randomization runs.

The two-command experiments show different tradeoffs:

- **Trot:** sharing diagonal commands increased final forward RMSE from 0.0262
  to 0.0502 m/s and reduced full-pattern match from 54.8% to 44.7%. Mean absolute
  yaw bias is similar, but yaw RMS is higher with two commands.
- **Bound:** sharing front/rear commands reduced mean yaw RMS from 0.1206 to
  0.0367 rad/s and improved minimum stance recall from 23.3% to 65.7%. Forward
  RMSE worsened from 0.0476 to 0.0656 m/s. The paired policy undertracks forward
  commands and overshoots reverse commands: −0.30 m/s produces −0.3936 m/s.
- **Pace:** sharing left/right commands increased forward RMSE from 0.0403 to
  0.0926 m/s and increased yaw drift and oscillation. At −0.30 m/s, the paired
  policy averages only −0.0871 m/s and foot 2 contacts the ground just 9.6% of
  the time. Its higher aggregate contact-pattern score does not resolve these
  tracking and support problems.

**Walk-4** averages about ±0.040 m/s for ±0.075 m/s commands. Faster reverse
motion produces substantial yaw drift: +0.1485 rad/s at −0.30 m/s. Its contact
timing and tracking are weaker than trot-4, despite surviving every final test.

All seven final policies survived all eight 20-second native tests, for **56/56**
completed trials. Survival alone does not establish a clean gait. The initial
contact reward does not fully enforce the intended footfalls; high contact
percentages can also mean a foot fails to swing. These are results from one
training seed per configuration and fixed nominal conditions.

**Training time is on par with the earlier runs.** Trot-4 recorded 27.36 minutes
versus 26.29 minutes for the accepted 2026-12-01 motor-only baseline, about 4%
longer. The seven current runs report 24.82–28.13 minutes each. Pace-4 spans a
recorded pause/resume clock discontinuity: its 27.84-minute monotonic counter
should not be read as uninterrupted calendar duration. Its later steady
throughput was about 12,000 transitions/s; the original training log is retained.
