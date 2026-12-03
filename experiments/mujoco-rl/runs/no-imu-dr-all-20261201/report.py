"""Summarize paired native trials and the completed randomized fine-tune."""
import hashlib
import json
import os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR', '/tmp/hrc-matplotlib')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

run = Path('/home/rainb/dev/HRC_Quad_RL/experiments/mujoco-rl/runs/no-imu-dr-all-20261201')
original = run.parent / 'no-imu-forward-20261201'
rows = [json.loads(line) for line in (run/'metrics.jsonl').read_text().splitlines()]
before = json.loads((run/'baseline-randomized.json').read_text())['results']
after = json.loads((run/'randomized-eval.json').read_text())['results']
nominal_before = json.loads((original/'native-eval.json').read_text())['results']
nominal_after = json.loads((run/'nominal-eval.json').read_text())['results']
assert before.keys() == after.keys() and len(after) == 128
names = ['+0.000', '+0.075', '-0.075', '+0.150', '-0.150', '+0.300', '-0.300', 'switch']

def stats(results):
    values = list(results)
    return {'trials': len(values), 'completed': sum(not x['fell'] for x in values),
            'mean_seconds': float(np.mean([x['seconds'] for x in values])),
            'mean_forward_rmse': float(np.mean([x['velocity_rmse'][0] for x in values])),
            'mean_forward_velocity': float(np.mean([x['mean_velocity'][0] for x in values]))}

commands = {}
for name in names:
    keys = [key for key in after if key.endswith('/'+name)]
    commands[name] = {'baseline': stats(before[key] for key in keys),
                      'fine_tuned': stats(after[key] for key in keys)}
common = [key for key in before if not before[key]['fell'] and not after[key]['fell']]
summary = {'initial_steps': rows[0]['steps'], 'final_steps': rows[-1]['steps'],
           'additional_steps': rows[-1]['steps']-rows[0]['steps'],
           'ppo_wall_seconds': rows[-1]['wall_seconds'],
           'source_commit': (run/'source-commit.txt').read_text().strip(),
           'domain_profile': json.loads((run/'randomization.json').read_text()),
           'training_domain_count': 512, 'gpu_evaluation_domain_count': 64,
           'native_evaluation_seeds': [20001, 20016], 'native_trial_duration_seconds': 20,
           'actor_inputs': 65, 'critic_inputs': 221,
           'final_gpu_eval_return': rows[-1]['eval/episode_reward'],
           'final_gpu_eval_episode_length': rows[-1]['eval/avg_episode_length'],
           'randomized_baseline': stats(before.values()),
           'randomized_fine_tuned': stats(after.values()),
           'rescued_trials': [key for key in before if before[key]['fell'] and not after[key]['fell']],
           'regressed_trials': [key for key in before if not before[key]['fell'] and after[key]['fell']],
           'common_survivors': {'baseline': stats(before[key] for key in common),
                                'fine_tuned': stats(after[key] for key in common)},
           'by_command': commands, 'nominal_results': nominal_after,
           'onnx_max_target_error_rad': max(x['max_onnx_target_error_rad'] for x in [*after.values(), *nominal_after.values()]),
           'checkpoint_sha256': hashlib.sha256((run/'latest.pkl').read_bytes()).hexdigest(),
           'onnx_sha256': hashlib.sha256((run/'actor.onnx').read_bytes()).hexdigest(),
           'limits': ['Finite physical pool during training; native evaluation uses 16 independently sampled domains.',
                      'Reported tracking error uses each trial up to its fall or timeout; common-survivor statistics are also provided.',
                      'Native and MJX contact trajectories can diverge numerically; results are reported separately.',
                      'No hardware test was performed.']}
(run/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout='constrained')
colors = ['#8b9299', '#157f79']
ax = axes[0,0]
ax.plot([(r['steps']-rows[0]['steps'])/1e6 for r in rows], [r['eval/episode_reward'] for r in rows], '-o', ms=3, color=colors[1])
ax.set(xlabel='Additional training transitions (millions)', ylabel='Held-out GPU evaluation return', title='All randomizations enabled')
x = np.arange(len(names)); labels = ['0', '+.075', '-.075', '+.15', '-.15', '+.30', '-.30', 'Switch']
ax = axes[0,1]
for i, (label, key) in enumerate([('Baseline','baseline'),('Fine-tuned','fine_tuned')]):
    ax.bar(x+(i-.5)*.36, [commands[n][key]['completed'] for n in names], width=.36, label=label, color=colors[i])
ax.set_xticks(x, labels, rotation=30); ax.set(ylim=(0,19), ylabel='Completed 20-second trials / 16', title='Paired native trials: survival'); ax.legend(fontsize=9, loc='upper center', ncol=2)
ax = axes[1,0]
for i, (label, key) in enumerate([('Baseline','baseline'),('Fine-tuned','fine_tuned')]):
    ax.bar(x+(i-.5)*.36, [commands[n][key]['mean_forward_rmse'] for n in names], width=.36, label=label, color=colors[i])
ax.set_xticks(x, labels, rotation=30); ax.set(ylabel='Mean forward RMSE (m/s)', xlabel='Forward command (m/s)', title='Randomized tracking (until fall/timeout)')
ax = axes[1,1]
ordered = sorted([n for n in names if n!='switch'], key=float)
cmd = np.array([float(n) for n in ordered])
ax.plot([-.32,.32],[-.32,.32], '--', color='#555', label='Perfect tracking')
for i, (label, data) in enumerate([('Baseline',nominal_before),('Fine-tuned',nominal_after)]):
    ax.plot(cmd, [data[n]['mean_velocity'][0] for n in ordered], '-o', ms=4, color=colors[i], label=label)
ax.set(xlabel='Commanded speed (m/s)', ylabel='Mean forward speed (m/s)', title='Nominal physics: retained performance'); ax.legend(fontsize=9)
for ax in axes.flat: ax.spines[['top','right']].set_visible(False)
fig.suptitle('No-IMU policy: domain-randomization fine-tuning', fontsize=15)
fig.savefig(run/'comparison.png', dpi=160);fig.savefig(run/'comparison.svg')
print(json.dumps({k:summary[k] for k in ('additional_steps','final_steps','ppo_wall_seconds','randomized_baseline','randomized_fine_tuned','common_survivors','onnx_max_target_error_rad')}, indent=2))
