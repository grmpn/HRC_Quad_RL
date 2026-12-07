"""Run five isolated trot reproducibility and randomization experiments."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from report_trot import DR_RUNS, NOMINAL_RUNS, aggregate, write_summary


def main():
    """Train serially, evaluate paired domains, and preserve every completed run."""
    scripts = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, default=scripts / "runs/gaits-20261206/trot-4/latest.pkl")
    args = parser.parse_args()
    baseline = args.baseline.resolve()
    if not baseline.is_file():
        parser.error("Baseline checkpoint does not exist")
    # Validate ancestry before creating any output or consuming GPU time.
    from policy import load_checkpoint
    payload, config = load_checkpoint(baseline)
    if not (config.gait_task and config.gait == "trot" and config.action_size == 4
            and config.gait_duty_factor == .6 and not config.domain_randomization
            and config.model_variant == "hardware" and payload["steps"] == 15_052_800):
        parser.error("Expected the completed 15,052,800-step nominal hardware trot-4 baseline")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "reference").mkdir()
    experiments = {name: {"duty": duty, "profile": "nominal", "initial_steps": 0}
                   for name, duty in zip(NOMINAL_RUNS, (.55, .65, .60))}
    experiments.update({name: {"duty": .60, "profile": profile, "initial_steps": payload["steps"]}
                        for name, profile in zip(DR_RUNS, ("mild", "aggressive"))})
    manifest = {"started_utc": datetime.now(timezone.utc).isoformat(), "pid": os.getpid(),
        "requested_steps_per_run": 15_000_000, "seed": 1, "domain_seed": 1,
        "baseline": os.path.relpath(baseline, output),
        "baseline_sha256": hashlib.sha256(baseline.read_bytes()).hexdigest(),
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(scripts.glob("*.py"))},
        "experiments": experiments, "runs": {}, "status": "running", "commands": []}
    source_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=scripts, text=True).strip()
    (output / "source-commit.txt").write_text(source_commit + "\n")
    env = {**os.environ, "XLA_FLAGS": "--xla_gpu_autotune_level=0",
           "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    summary = scripts / "TROT_EXPERIMENT_SUMMARY.md"

    def save():
        temporary = output / "suite.tmp"
        temporary.write_text(json.dumps(manifest, indent=2) + "\n")
        temporary.replace(output / "suite.json")
        write_summary(output, summary)

    def run(script, arguments, log, cpu=False):
        command = [sys.executable, str(scripts / script), *map(str, arguments)]
        manifest["commands"].append(command)
        save()
        print("Running: " + " ".join(command), flush=True)
        with log.open("x") as stream:
            subprocess.run(command, env={**env, **({"JAX_PLATFORMS": "cpu"} if cpu else {})},
                           stdout=stream, stderr=subprocess.STDOUT, check=True)

    def randomized_evaluations(checkpoint, folder, label):
        for profile in ("mild", "aggressive"):
            run("evaluate.py", [checkpoint, "--randomized", "--domain-profile", profile,
                "--seeds", "16", "--seed-start", "20001", "--seconds", "20",
                "--output", folder / f"{profile}-eval.json"], output / f"{label}.{profile}-eval.log", cpu=True)

    save()
    try:
        for name, spec in experiments.items():
            manifest["current"] = name
            manifest["runs"][name] = {"status": "training"}
            save()
            destination = output / name
            arguments = ["--num-envs", "512", "--batch-size", "128", "--critic-width", "128",
                "--steps", "15000000", "--evals", "16", "--eval-envs", "32", "--seed", "1", "--output", destination]
            if spec["profile"] == "nominal":
                arguments += ["--no-imu", "--gait", "trot", "--gait-duty-factor", spec["duty"],
                    "--model-variant", "hardware", "--feet-only", "--simulation-dt", ".002"]
            else:
                arguments += ["--resume", baseline, "--domain-randomization", "--domain-profile", spec["profile"],
                    "--domain-count", "512", "--domain-seed", "1", "--learning-rate", ".0001"]
            run("train.py", arguments, output / f"{name}.train.log")
            manifest["runs"][name]["status"] = "evaluating"
            save()
            checkpoint = destination / "latest.pkl"
            run("export_onnx.py", [checkpoint, "--output", destination / "actor.onnx"],
                output / f"{name}.export.log", cpu=True)
            run("evaluate.py", [checkpoint, "--onnx", destination / "actor.onnx", "--seconds", "20",
                "--output", destination / "native-eval.json"], output / f"{name}.eval.log", cpu=True)
            evaluation = json.loads((destination / "native-eval.json").read_text())
            if evaluation["training_steps"] - spec["initial_steps"] != 15_052_800:
                raise ValueError("Unexpected completed training budget")
            if spec["profile"] != "nominal":
                randomized_evaluations(checkpoint, destination, name)
            manifest["runs"][name].update(status="complete", steps=evaluation["training_steps"],
                **aggregate(evaluation["results"]))
            save()
            print(json.dumps({"experiment": name, **manifest["runs"][name]}), flush=True)
        manifest["current"] = "reference-evaluation"
        save()
        randomized_evaluations(baseline, output / "reference", "reference")
        if hashlib.sha256(baseline.read_bytes()).hexdigest() != manifest["baseline_sha256"]:
            raise ValueError("Baseline changed during suite")
        manifest.update(status="complete", finished_utc=datetime.now(timezone.utc).isoformat())
        manifest.pop("current", None)
    except BaseException as error:
        manifest.update(status="failed", error=repr(error))
        raise
    finally:
        save()


if __name__ == "__main__":
    main()
