"""Train and evaluate fresh nominal gait policies serially on one GPU."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from report_gaits import write_summary


EXPERIMENTS = ("trot-4", "bound-4", "pace-4", "walk-4", "trot-2", "bound-2", "pace-2")


def main():
    """Keep each run separate and stop on errors without replacing artifacts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=15_000_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--experiments", nargs="+", choices=EXPERIMENTS, default=EXPERIMENTS)
    args = parser.parse_args()
    if args.steps < 1 or len(set(args.experiments)) != len(args.experiments):
        parser.error("Steps must be positive and experiments unique")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    scripts = Path(__file__).resolve().parent
    env = {**os.environ, "XLA_FLAGS": "--xla_gpu_autotune_level=0",
           "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    manifest = {"started_utc": datetime.now(timezone.utc).isoformat(), "pid": os.getpid(),
                "requested_steps_per_run": args.steps, "seed": args.seed,
                "source_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(scripts.glob("*.py"))},
                "experiments": list(args.experiments), "status": "running", "runs": {}}

    def save():
        temporary = output / "suite.tmp"
        temporary.write_text(json.dumps(manifest, indent=2) + "\n")
        temporary.replace(output / "suite.json")
        write_summary(output, scripts / "EXPERIMENT_SUMMARY.md")

    def run(script, arguments, log, cpu=False):
        command = [sys.executable, str(scripts / script), *map(str, arguments)]
        print("Running: " + " ".join(command), flush=True)
        with log.open("x") as stream:
            subprocess.run(command, env={**env, **({"JAX_PLATFORMS": "cpu"} if cpu else {})},
                           stdout=stream, stderr=subprocess.STDOUT, check=True)

    save()
    try:
        for name in args.experiments:
            gait, actions = name.split("-")
            destination = output / name
            manifest["current"] = name
            manifest["runs"][name] = {"status": "training"}
            save()
            run("train.py", ["--no-imu", "--gait", gait, "--model-variant", "hardware",
                "--feet-only", "--simulation-dt", ".002", "--num-envs", "512",
                "--batch-size", "128", "--critic-width", "128", "--steps", args.steps,
                "--evals", "16", "--eval-envs", "32", "--seed", args.seed,
                "--output", destination, *(["--symmetric-actions"] if actions == "2" else [])],
                output / f"{name}.train.log")
            manifest["runs"][name]["status"] = "evaluating"
            save()
            checkpoint = destination / "latest.pkl"
            run("export_onnx.py", [checkpoint, "--output", destination / "actor.onnx"],
                output / f"{name}.export.log", cpu=True)
            run("evaluate.py", [checkpoint, "--onnx", destination / "actor.onnx",
                "--seconds", "20", "--output", destination / "native-eval.json"],
                output / f"{name}.eval.log", cpu=True)
            evaluation = json.loads((destination / "native-eval.json").read_text())
            cases = list(evaluation["results"].values())
            moving = [case for case in cases if len(case["commands"]) == 1 and case["commands"][0] != 0]
            manifest["runs"][name].update(status="complete", steps=evaluation["training_steps"],
                survived=sum(not case["fell"] for case in cases), trials=len(cases),
                moving_forward_rmse=sum(case["velocity_rmse"][0] for case in moving) / len(moving),
                moving_whole_pattern_match=sum(case["gait"]["whole_pattern_match"] for case in moving) / len(moving),
                minimum_stance_recall=min(min(case["gait"]["stance_contact_recall"]) for case in moving))
            save()
            print(json.dumps({"experiment": name, **manifest["runs"][name]}), flush=True)
        manifest["status"] = "complete"
    except BaseException as error:
        manifest.update(status="failed", error=repr(error))
        raise
    finally:
        save()


if __name__ == "__main__":
    main()
