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

Mild DR preserves nominal tracking (moving RMSE 0.02569 m/s; 8/8 survival).
It completes 128/128 mild-domain trials (moving RMSE 0.03084 m/s) and 124/128
aggressive-domain trials (0.06137 m/s). All four aggressive-test failures occur
at +0.30 m/s, on seeds 20002, 20003, 20005, and 20009. Failed-trial averages stop
at the fall, so use the paired full-duration comparisons once available.

The aggressive fine-tune and the original policy's paired robustness evaluations
are still pending.
