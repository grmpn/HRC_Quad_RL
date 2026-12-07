"""Build the master experiment summary from saved native evaluation results."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path


def write_summary(suite, output):
    """Refresh measured tables and leave unfinished experiments explicitly pending."""
    suite, output = Path(suite).resolve(), Path(output).resolve()
    scripts = Path(__file__).resolve().parent
    manifest_path = suite / "suite.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    experiments = manifest.get("experiments", ["trot-4", "bound-4", "pace-4", "walk-4", "trot-2", "bound-2", "pace-2"])

    def link(path, label):
        return f"[{label}]({os.path.relpath(path, output.parent)})"

    lines = ["# Master locomotion experiment summary", "",
        f"Updated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}.", "",
        "The current comparison trains seven fresh policies on the 3.9 kg hardware model, "
        "with no domain randomization and 15 million requested transitions per policy. "
        "Each uses the phase-aware actor, forward tracking, lateral/yaw penalties, and "
        "explicit stance/swing contact reward. PPO rounds the budget to full batches.", "",
        "Each native MuJoCo test starts from the fixed settled pose and requests 20 seconds. "
        "The averages include startup and all samples until completion or a fall. "
        "Forward and lateral velocity are whole-robot COM velocities in the nose frame (m/s); "
        "yaw is signed yaw rate (rad/s), with zero commanded yaw. Yaw RMS is also shown "
        "because a signed average can hide oscillation. Contact is force magnitude >1 N "
        "at the end of each 20 ms control interval.", "",
        "Foot order: **1 rear right, 2 front right, 3 front left, 4 rear left**. "
        "Contact percentages are fractions of all observed samples, not desired stance fractions. "
        "The switching test uses equal segments: stop, +0.15, stop, −0.15, stop m/s. "
        "Its row reports the average over that entire sequence.", "",
        "## Current experiment status", "",
        "| Policy | Actions | State | Saved transitions | Native tests survived |",
        "| --- | ---: | --- | ---: | ---: |"]
    for name in experiments:
        record = manifest.get("runs", {}).get(name, {})
        state = record.get("status", "pending")
        metrics = suite / name / "metrics.jsonl"
        steps = record.get("steps")
        if steps is None and metrics.exists():
            for raw in reversed(metrics.read_text().splitlines()):
                try:
                    steps = json.loads(raw)["steps"]
                    break
                except (ValueError, KeyError):
                    continue
        survived = f"{record['survived']}/{record['trials']}" if "survived" in record else "pending"
        count = f"{steps:,}" if steps is not None else "—"
        lines.append(f"| {name} | {name[-1]} | {state} | {count} | {survived} |")
    lines += ["", f"Suite records: {link(manifest_path, 'suite.json')}. "
              "Results below appear only after native evaluation completes.", ""]
    source_commit = suite / "source-commit.txt"
    if source_commit.exists():
        lines.extend([f"Launch source commit: `{source_commit.read_text().strip()}`. "
                      "The source hashes in suite.json identify the exact files used for training.", ""])
    validation = suite / "validation.json"
    if validation.exists():
        lines.extend([f"Checkpoint, configuration, numerical, and provenance checks: "
                      f"{link(validation, 'validation.json')}.", ""])

    completed = []
    for name in experiments:
        source = suite / name / "native-eval.json"
        if not source.exists():
            continue
        cases = list(json.loads(source.read_text())["results"].values())
        moving = [case for case in cases if len(case["commands"]) == 1 and case["commands"][0] != 0]
        metrics = [json.loads(raw) for raw in (suite / name / "metrics.jsonl").read_text().splitlines()]
        completed.append((name, moving, metrics[-1]["wall_seconds"] / 60))
    if completed:
        lines.extend(["## Comparison across moving commands", "",
            "Each average below weights the six fixed moving commands equally: ±0.075, ±0.15, "
            "and ±0.30 m/s. Standing and switching are excluded. Mean absolute average yaw "
            "takes the absolute value of each trial's signed mean before averaging, so opposite "
            "turning biases do not cancel. Mean yaw RMS also captures oscillation. "
            "Minimum stance recall is the worst foot in any of those six trials. "
            "Use the per-command tables below to inspect individual failures.", "",
            "| Policy | Moving trials completed | Mean vx RMSE (m/s) | Mean absolute avg yaw (rad/s) | Mean yaw RMS (rad/s) | Mean full-pattern match % | Minimum stance recall % | Reported training min |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for name, moving, minutes in completed:
            count = len(moving)
            survived = sum(not case["fell"] for case in moving)
            vx_rmse = sum(case["velocity_rmse"][0] for case in moving) / count
            yaw_bias = sum(abs(case["mean_velocity"][2]) for case in moving) / count
            yaw_rms = sum(case["velocity_rmse"][2] for case in moving) / count
            pattern = sum(case["gait"]["whole_pattern_match"] for case in moving) / count
            stance = min(min(case["gait"]["stance_contact_recall"]) for case in moving)
            lines.append(f"| {name} | {survived}/{count} | {vx_rmse:.4f} | {yaw_bias:.4f} | {yaw_rms:.4f} | {100*pattern:.1f} | {100*stance:.1f} | {minutes:.2f} |")
        lines.extend(["",
            "Training time is the PPO loop's recorded monotonic elapsed counter, including compilation "
            "and GPU evaluations but excluding environment setup, ONNX export, and native tests. "
            "It is not necessarily uninterrupted calendar time. Full-pattern percentages depend "
            "on the gait's desired stance schedule; compare them together with stance recall "
            "and velocity tracking.", ""])
    findings = suite / "findings.md"
    if findings.exists():
        lines.extend(["## Findings", "", findings.read_text().strip(), ""])
    for filename, title in (("comparison.png", "Velocity, yaw, and foot-contact comparison"),
                            ("contact-phase.png", "Observed contacts versus desired stance phase at +0.15 m/s")):
        chart = suite / filename
        if chart.exists():
            lines.extend(["!" + link(chart, title), ""])

    def table(title, source, reference=False):
        lines.extend([f"## {title}", ""])
        if not source.exists():
            lines.extend(["Pending training and native evaluation.", ""])
            return
        data = json.loads(source.read_text())
        lines.extend([f"{data['training_steps']:,} saved transitions. Source: {link(source, 'native evaluation')}. "
                      + ("Legacy 4.045104 kg model; physical parameters differ from the current experiments." if reference else
                         f"Checkpoint: {link(source.with_name('latest.pkl'), 'latest.pkl')}."), "",
            "| Command vx | Avg vx | vx RMSE | Avg vy | Avg yaw | Yaw RMS | Foot 1 % | Foot 2 % | Foot 3 % | Foot 4 % | Time / result |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"])
        for name, case in data["results"].items():
            command = f"{case['commands'][0]:+.3f}" if len(case["commands"]) == 1 else "switch"
            vx, vy, yaw = case["mean_velocity"]
            rmse = case["velocity_rmse"]
            contacts = " | ".join(f"{100*x:.1f}" for x in case["contact_fraction"])
            result = "FELL" if case["fell"] else "completed"
            lines.append(f"| {command} | {vx:+.4f} | {rmse[0]:.4f} | {vy:+.4f} | {yaw:+.4f} | {rmse[2]:.4f} | {contacts} | {case['seconds']:.2f} s / {result} |")
        lines.append("")
        if not reference:
            lines.extend(["Stance recall is the percentage of scheduled stance samples actually loaded; "
                          "full-pattern match requires all four feet to match their desired contact state in the same sample.", "",
                "| Command vx | Stance recall foot 1 % | Foot 2 % | Foot 3 % | Foot 4 % | Full-pattern match % |",
                "| --- | ---: | ---: | ---: | ---: | ---: |"])
            for case in data["results"].values():
                command = f"{case['commands'][0]:+.3f}" if len(case["commands"]) == 1 else "switch"
                gait = case["gait"]
                contacts = " | ".join(f"{100*x:.1f}" for x in gait["stance_contact_recall"])
                lines.append(f"| {command} | {contacts} | {100*gait['whole_pattern_match']:.1f} |")
            lines.append("")

    for name in experiments:
        table(name, suite / name / "native-eval.json")
    available = [name for name in experiments if (suite / name / "native-eval.json").exists()]
    if available:
        lines.extend(["## Run a completed policy", "",
            "From the repository root, replace `POLICY` with one of: "
            + ", ".join(f"`{name}`" for name in available) + ".", "", "```bash",
            ".venv/bin/python experiments/mujoco-rl/play.py \\",
            f"  {os.path.relpath(suite, scripts.parents[1])}/POLICY/latest.pkl", "```", "",
            "W/S adjust forward/backward speed, Space stops, R resets, and Esc closes the viewer.", ""])
    lines.extend(["## Historical references", "",
        "The accepted motor-only baseline and its randomized fine-tune are included for context. "
        "Both tables below use nominal native evaluation. The randomized policy received "
        "15,052,800 additional transitions after the baseline's 15,052,800. "
        "These policies used the legacy model and lacked actor phase inputs and explicit stance rewards; "
        "differences from the new runs cannot be attributed to gait alone.", ""])
    table("Motor-only baseline — 2026-12-01", scripts / "runs/no-imu-forward-20261201/native-eval.json", True)
    table("All-randomizations fine-tune — 2026-12-01", scripts / "runs/no-imu-dr-all-20261201/nominal-eval.json", True)
    lines.extend(["## Interpretation", "",
        "Compare average vx with the requested command and use vx RMSE to detect variation. "
        "Average yaw shows directional drift; yaw RMS shows its magnitude including oscillation. "
        "Low stance recall identifies unloaded feet during their intended support phase. "
        "High overall contact percentages alone can also mean a foot never swings.", "",
        "These are deterministic tests of one training seed per configuration. "
        "A fall shortens the averaging window and makes that row less comparable to a complete test. "
        "The foot-only collision approximation and nominal tests do not establish hardware robustness.", "",
        "Rebuild this document:", "", "```bash",
        f".venv/bin/python experiments/mujoco-rl/report_gaits.py {os.path.relpath(suite, scripts.parents[1])}", "```", ""])
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    temporary.write_text("\n".join(lines))
    temporary.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("EXPERIMENT_SUMMARY.md"))
    args = parser.parse_args()
    write_summary(args.suite, args.output)


if __name__ == "__main__":
    main()
