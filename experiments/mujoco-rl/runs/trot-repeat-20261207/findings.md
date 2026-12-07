The nominal repeat supports the original trot result. Duty 0.60 with seed 1
survives all eight native trials and improves the moving-command averages over
seed 0: forward RMSE 0.02622 → 0.02271 m/s, yaw RMS 0.07840 → 0.06453 rad/s,
and whole-pattern match 54.82% → 62.68%. Learning was faster with seed 1:
at 5M steps its moving RMSE was 0.06855 versus 0.13575 m/s, and at 10M it was
0.03582 versus 0.06736. These two seeds support repeatability of the strong
final trot performance, but do not establish a statistical success rate.

Among the three fresh seed-1 runs, duty 0.60 has the lowest moving-command
RMSE and yaw RMS and the highest mean contact-pattern match. Duty 0.55 is
close in tracking and has slightly stronger worst-foot stance recall (77.38%
versus 75.83%). Duty 0.65 is weaker on those aggregate metrics, although its
mean speed at fast reverse is closer to the command than duty 0.55's.
Contact-match targets differ with duty factor, so their percentages are not
an identical classification task. All 24 final nominal trials survive.

The new duty-0.60 policy has a stopping tradeoff: standing vx RMSE is 0.01882
m/s versus 0.00234 for the original, and switching RMSE is 0.03566 versus
0.02602. Duty 0.55 has standing/switching RMSE 0.00335/0.02011 m/s. Thus the
new 0.60 run is strongest on steady moving commands, while 0.55 is the more
balanced new nominal candidate when stopping matters. The original checkpoint
remains the common starting point for both DR branches as specified.

Both DR branches completed 15,052,800 additional transitions. Their held-out
survival results are:

| Evaluation profile | Original | Mild DR | Aggressive DR |
| --- | ---: | ---: | ---: |
| Mild | 123/128 | 128/128 | 128/128 |
| Aggressive | 112/128 | 124/128 | 127/128 |

Paired full-duration comparisons confirm tracking gains without relying on
shortened failed trials. On the 123 mild-domain trials all policies completed,
all-command vx RMSE fell from 0.04310 m/s to 0.02737 with mild DR (36.5% lower)
and 0.02980 with aggressive DR (30.9% lower). On the 112 shared surviving
aggressive-domain trials, it fell from 0.06397 to 0.04784 (25.2% lower) and
0.04132 (35.4% lower), respectively. Neither fine-tune introduced a survival
regression relative to the original on either sampled test distribution.

Mild DR is the better default for nominal/mild conditions in this comparison:
its moving RMSE is 0.02569 nominal and 0.03084 on mild domains, versus
0.02763 and 0.03555 for aggressive DR. It also retains stronger nominal contact
timing (61.05% whole-pattern match versus 50.68%) and lower yaw RMS
(0.06548 versus 0.08842 rad/s).

Aggressive DR is preferable when the broader friction/calibration uncertainties
are relevant. On aggressive domains it reduces moving RMSE from mild DR’s
0.06137 to 0.05562 m/s and recovers three of its four failed trials. Restricting
the comparison to their 124 shared surviving trials, all-command RMSE improves
from 0.04903 to 0.04340 m/s (11.5%). On mild domains it instead increases
all-command RMSE by 9.9%. This is a robustness tradeoff, not a uniform improvement.

The remaining failure is +0.30 m/s on aggressive seed 20009. The original falls
at 1.80 s, mild DR at 4.22 s, and aggressive DR at 13.14 s; none completes the
20-second trial. The stronger profile changes several uncertainties together,
so this experiment does not isolate the effects of friction and encoder offsets.
These are simulation results within the stated distributions, not hardware validation.

### Learning speed of the nominal policies

Moving-command RMSE in m/s; every intermediate trial here survived. Sources
and hashes are retained in `runs/trot-repeat-20261207/learning-curve.json`,
along with the underlying intermediate native evaluations.

| Policy | 5,017,600 steps | 10,035,200 steps | 15,052,800 steps |
| --- | ---: | ---: | ---: |
| original-trot-4 | 0.13575 | 0.06736 | 0.02622 |
| trot-4-duty055 | 0.05746 | 0.04286 | 0.02776 |
| trot-4-duty065 | 0.06634 | 0.04421 | 0.03406 |
| trot-4-duty060 | 0.06855 | 0.03582 | 0.02271 |

### Mild domains by command

Each entry uses the same 16 domain seeds. RMSE averages include trials that
end at a fall; consult the paired full-duration comparison above for a
duration-controlled estimate. Units are m/s.

| Command | Original survived | Mild DR survived | Aggressive DR survived | Original RMSE | Mild DR RMSE | Aggressive DR RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| +0.000 | 16/16 | 16/16 | 16/16 | 0.00473 | 0.00997 | 0.00529 |
| +0.075 | 16/16 | 16/16 | 16/16 | 0.03577 | 0.02322 | 0.02637 |
| -0.075 | 16/16 | 16/16 | 16/16 | 0.03725 | 0.02598 | 0.02732 |
| +0.150 | 16/16 | 16/16 | 16/16 | 0.04601 | 0.02695 | 0.03634 |
| -0.150 | 15/16 | 16/16 | 16/16 | 0.05008 | 0.03070 | 0.03651 |
| +0.300 | 13/16 | 16/16 | 16/16 | 0.08718 | 0.03436 | 0.03904 |
| -0.300 | 15/16 | 16/16 | 16/16 | 0.08286 | 0.04380 | 0.04773 |
| switch | 16/16 | 16/16 | 16/16 | 0.03687 | 0.02854 | 0.02699 |

### Aggressive domains by command

Each entry uses the same 16 domain seeds. RMSE averages include trials that
end at a fall; consult the paired full-duration comparison above for a
duration-controlled estimate. Units are m/s.

| Command | Original survived | Mild DR survived | Aggressive DR survived | Original RMSE | Mild DR RMSE | Aggressive DR RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| +0.000 | 16/16 | 16/16 | 16/16 | 0.00828 | 0.01149 | 0.00789 |
| +0.075 | 15/16 | 16/16 | 16/16 | 0.05105 | 0.03033 | 0.03263 |
| -0.075 | 15/16 | 16/16 | 16/16 | 0.06903 | 0.04083 | 0.03840 |
| +0.150 | 13/16 | 16/16 | 16/16 | 0.08509 | 0.04121 | 0.04474 |
| -0.150 | 14/16 | 16/16 | 16/16 | 0.09153 | 0.06211 | 0.04923 |
| +0.300 | 11/16 | 12/16 | 15/16 | 0.14584 | 0.09961 | 0.09872 |
| -0.300 | 13/16 | 16/16 | 16/16 | 0.13972 | 0.09414 | 0.07003 |
| switch | 15/16 | 16/16 | 16/16 | 0.05966 | 0.04171 | 0.03380 |

### Playback

From the repository root, the duty-0.55 policy is:

```bash
.venv/bin/python experiments/mujoco-rl/play.py experiments/mujoco-rl/runs/trot-repeat-20261207/trot-4-duty055/latest.pkl
```

Replace `trot-4-duty055` with `trot-4-duty065`, `trot-4-duty060`,
`trot-4-dr-mild`, or `trot-4-dr-aggressive` for the other policies.
Add `--randomized --domain-seed 20001` to use a DR policy’s saved profile.
For a paired stress test of any policy, also pass `--domain-profile aggressive`.
W/S adjust speed, Space stops, R resets, and Esc closes the viewer.
