"""Write a separate trot duty-factor and domain-randomization comparison."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path


NOMINAL_RUNS = ("trot-4-duty055", "trot-4-duty065", "trot-4-duty060")
DR_RUNS = ("trot-4-dr-mild", "trot-4-dr-aggressive")


def aggregate(results):
    """Weight trials equally and retain survival alongside tracking metrics."""
    cases = list(results.values())
    moving = [c for c in cases if len(c["commands"]) == 1 and c["commands"][0] != 0]
    mean = lambda values: sum(values) / len(values)
    return {"survived": sum(not c["fell"] for c in cases), "trials": len(cases),
            "moving_vx_rmse": mean([c["velocity_rmse"][0] for c in moving]),
            "all_vx_rmse": mean([c["velocity_rmse"][0] for c in cases]),
            "yaw_bias": mean([abs(c["mean_velocity"][2]) for c in moving]),
            "yaw_rms": mean([c["velocity_rmse"][2] for c in moving]),
            "pattern": mean([c["gait"]["whole_pattern_match"] for c in moving]),
            "min_stance": min(min(c["gait"]["stance_contact_recall"]) for c in moving)}


def write_summary(suite, output):
    """Regenerate measured results; missing evaluations remain pending."""
    suite, output = Path(suite).resolve(), Path(output).resolve()
    manifest = json.loads((suite / "suite.json").read_text())
    baseline = Path(manifest["baseline"])
    if not baseline.is_absolute():
        baseline = (suite / baseline).resolve()
    paths = {"original-trot-4": baseline.parent, **{n: suite / n for n in manifest["experiments"]}}
    link = lambda p, title: f"[{title}]({os.path.relpath(p, output.parent)})"
    lines = ["# Trot-4 duty-factor and randomization experiments", "",
        f"Updated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}; suite **{manifest['status']}**.", "",
        "Three fresh nominal policies use duty factors 0.55, 0.65, and 0.60, all with seed 1. "
        "The original duty-0.60 policy used seed 0. Each fresh run requests 15M transitions. "
        "The mild and aggressive DR branches independently warm-start the original 15,052,800-step "
        "trot-4 policy and each request 15M additional transitions, with seed/domain seed 1 and "
        "learning rate 1e-4. PPO rounds budgets to complete batches. Optimizers restart for fine-tuning.", "",
        "All runs retain the 3.9 kg hardware model, four independent hip actions, motor-only "
        "67-input phase-aware actor, speed-dependent cadence, rewards, 512 training environments, "
        "2 ms physics, 20 ms control, and 128/128/128 networks. The critic has 155 nominal or "
        "223 randomized inputs. Model XML and historical checkpoints are preserved.", "",
        "One new seed tests sensitivity to initialization; it cannot establish statistical reproducibility. "
        "The duty-factor comparison controls the seed. DR branches have twice the total training budget "
        "of the nominal reference, so improvements are not solely attributable to randomization.", "",
        f"Records: {link(suite / 'suite.json', 'suite.json')}. "
        f"Baseline: {link(baseline, 'original checkpoint')}. "
        "Exact source hashes, commands, checkpoint ancestry, and randomization ranges are retained.", "",
        "## Training status", "",
        "| Run | Duty | Training profile | Status | Saved transitions | Added transitions | PPO minutes |",
        "| --- | ---: | --- | --- | ---: | ---: | ---: |"]
    for name, spec in manifest["experiments"].items():
        state = manifest["runs"].get(name, {})
        metrics_path = suite / name / "metrics.jsonl"
        metrics = [json.loads(s) for s in metrics_path.read_text().splitlines()] if metrics_path.exists() else []
        last = metrics[-1] if metrics else {}
        steps = last.get("steps")
        count = f"{steps:,}" if steps is not None else "pending"
        added = f"{steps - spec['initial_steps']:,}" if steps is not None else "pending"
        minutes = f"{last['wall_seconds'] / 60:.2f}" if last else "pending"
        lines.append(f"| {name} | {spec['duty']:.2f} | {spec['profile']} | {state.get('status', 'pending')} | {count} | {added} | {minutes} |")
    lines += ["", "PPO timing includes compilation and GPU evaluation, excluding physical-model pool setup and native tests.", "",
        "## Randomization ranges", "",
        "Uniform physical/calibration parameters remain fixed within an episode. Encoder zero error "
        "affects both measured hip angle and servo position error; it is not resampled as white noise. "
        "Both foot and floor friction are changed together. Passive spring parameters and joint limits remain unchanged.", "",
        "| Property | Previous mild profile | Aggressive profile |", "| --- | --- | --- |",
        "| Sliding friction | 0.6–1.2 | 0.3–1.5 |",
        "| Hip encoder zero offset | ±0.01 rad (±0.57°) | ±3° |",
        "| q/dq/torque noise σ | 0.003 rad / 0.05 rad/s / 0.1 N m | 0.006 rad / 0.1 rad/s / 0.2 N m |",
        "| Total additional action + observation delay | 0–10 ms | 0–16 ms |",
        "| Torso / leg mass and inertia factors | 0.9–1.1 / 0.95–1.05 | 0.8–1.2 / 0.9–1.1 |",
        "| Torso COM x/y/z offset | ±5/5/3 mm | ±10/10/5 mm |",
        "| Motor kp and kd factors | 0.9–1.1 | 0.8–1.2 |",
        "| Torque-limit factor | 0.9–1.0 | 0.8–1.0 |",
        "| Viscous damping / hip armature factors | 0.8–1.2 / 0.9–1.1 | 0.6–1.4 / 0.8–1.2 |",
        "| Added hip / knee Coulomb friction | 0.01–0.05 / 0.002–0.01 N m | 0.005–0.08 / 0.001–0.02 N m |",
        "| Contact time-constant / damping-ratio factors | 0.8–1.2 / 0.9–1.1 | 0.6–1.4 / 0.8–1.2 |",
        "| Floor roll/pitch | ±2° | ±3° |",
        "| Torque bias / scale | ±0.2 N m / 0.95–1.05 | ±0.4 N m / 0.9–1.1 |",
        "| Initial hip / base roll-pitch offset | ±0.02 rad / ±2° | ±0.04 rad / ±3° |",
        "| Horizontal pushes | 1–3 N | 2–5 N |", "",
        "Pushes last 0.1 s and recur every 3–6 s in both profiles. Each training pool contains "
        "512 domains; GPU evaluation uses 64 independent domains (domain seed + 10000). "
        "Native tests use fresh seeds 20001–20016, paired across policies and profiles. "
        "The aggressive ranges are stress-test assumptions, not measured hardware distributions.", "",
        "## Native evaluation", "",
        "Every trial requests 20 seconds: stand, ±0.075, ±0.15, ±0.30 m/s, and "
        "stop/forward/stop/reverse/stop. Averages include startup and stop at a fall. "
        "Moving metrics weight the six constant nonzero commands equally. Signed mean yaw "
        "can hide oscillation, so yaw RMS is reported too. Contact means force magnitude >1 N. "
        "Whole-pattern match checks all four feet together against each policy's duty schedule; "
        "different duties have different contact targets. Minimum stance recall is the worst foot/trial.", ""]
    for profile in ("nominal", "mild", "aggressive"):
        filename = "native-eval.json" if profile == "nominal" else f"{profile}-eval.json"
        names = list(paths) if profile == "nominal" else ["original-trot-4", *DR_RUNS]
        lines += [f"### {profile.capitalize()} conditions", "",
            "| Policy | Survived | Moving vx RMSE | Mean absolute avg yaw | Mean yaw RMS | Full-pattern % | Minimum stance recall % | Data |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
        loaded = {}
        for name in names:
            folder = suite / "reference" if profile != "nominal" and name == "original-trot-4" else paths[name]
            source = folder / filename
            if not source.exists():
                lines.append(f"| {name} | pending | — | — | — | — | — | — |")
                continue
            results = json.loads(source.read_text())["results"]
            loaded[name] = results
            a = aggregate(results)
            lines.append(f"| {name} | {a['survived']}/{a['trials']} | {a['moving_vx_rmse']:.5f} | {a['yaw_bias']:.5f} | {a['yaw_rms']:.5f} | {100*a['pattern']:.2f} | {100*a['min_stance']:.2f} | {link(source, 'JSON')} |")
        lines.append("")
        if profile != "nominal" and "original-trot-4" in loaded:
            reference = loaded["original-trot-4"]
            for name in DR_RUNS:
                if name not in loaded:
                    continue
                result = loaded[name]
                shared = [k for k in reference if not reference[k]["fell"] and not result[k]["fell"]]
                recovered = sum(reference[k]["fell"] and not result[k]["fell"] for k in reference)
                regressed = sum(not reference[k]["fell"] and result[k]["fell"] for k in reference)
                if shared:
                    before = sum(reference[k]["velocity_rmse"][0] for k in shared) / len(shared)
                    after = sum(result[k]["velocity_rmse"][0] for k in shared) / len(shared)
                    lines += [f"{name}: paired full-duration vx RMSE **{before:.5f} → {after:.5f} m/s** "
                        f"over {len(shared)} shared surviving trials; {recovered} recovered failures and {regressed} survival regressions.", ""]
    for name, folder in paths.items():
        source = folder / "native-eval.json"
        if not source.exists():
            continue
        lines += [f"### {name}: nominal commands", "",
            "| Command | Avg vx | vx RMSE | Avg vy | Avg yaw | Yaw RMS | Foot 1 % | Foot 2 % | Foot 3 % | Foot 4 % | Pattern % | Duration / result |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
        for case in json.loads(source.read_text())["results"].values():
            command = f"{case['commands'][0]:+.3f}" if len(case["commands"]) == 1 else "switch"
            vx, vy, yaw = case["mean_velocity"]
            rmse = case["velocity_rmse"]
            contacts = " | ".join(f"{100*x:.1f}" for x in case["contact_fraction"])
            lines.append(f"| {command} | {vx:+.4f} | {rmse[0]:.4f} | {vy:+.4f} | {yaw:+.4f} | {rmse[2]:.4f} | {contacts} | {100*case['gait']['whole_pattern_match']:.1f} | {case['seconds']:.2f} s / {'FELL' if case['fell'] else 'completed'} |")
        lines += ["", "Foot order: 1 rear right, 2 front right, 3 front left, 4 rear left.", ""]
    findings = suite / "findings.md"
    if findings.exists():
        lines += ["## Findings", "", findings.read_text().strip(), ""]
    for chart in ("comparison.png", "robustness.png"):
        if (suite / chart).exists():
            lines += ["!" + link(suite / chart, chart.removesuffix(".png")), ""]
    if (suite / "validation.json").exists():
        lines += [f"Artifact checks: {link(suite / 'validation.json', 'validation.json')}.", ""]
    temporary = output.with_suffix(".tmp")
    temporary.write_text("\n".join(lines))
    temporary.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("TROT_EXPERIMENT_SUMMARY.md"))
    args = parser.parse_args()
    write_summary(args.suite, args.output)
