"""Train asymmetric PPO on the quadruped MJCF with MJX and Brax."""

import argparse
from dataclasses import asdict, replace
from datetime import datetime
from functools import partial
import importlib.metadata
import json
import os
from pathlib import Path
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(Path(__file__).parent / ".jax_cache"))

import jax
from brax.training.agents.ppo import train as ppo

from environment import Quadruped, reward_weights, wrap_for_training
from model import Config
from policy import NETWORK, expand_critic, load_checkpoint, network_factory, save_checkpoint


def main():
    """Train, log scalar metrics, and save policies usable by play.py."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=20_000_000)
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--minibatches", type=int, default=4)
    parser.add_argument("--unroll-length", type=int, default=20)
    parser.add_argument("--evals", type=int, default=11)
    parser.add_argument("--eval-envs", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--critic-width", type=int, default=256, help="width of each of the three critic layers")
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--forward-limit", type=float, default=0.3)
    parser.add_argument("--lateral-limit", type=float, default=0.1)
    parser.add_argument("--yaw-limit", type=float, default=0.5)
    parser.add_argument("--simulation-dt", type=float, default=0.0005)
    parser.add_argument("--model-variant", choices=("hardware", "legacy"), default="hardware")
    parser.add_argument("--collision-hull-vertices", type=int, default=16, help="0 keeps full collision hulls")
    parser.add_argument("--feet-only", action="store_true", help="only foot spheres collide with the floor")
    parser.add_argument("--no-imu", action="store_true", help="hip position/velocity/torque and forward command only")
    parser.add_argument("--gait-speed-scale", type=float, default=1.0)
    parser.add_argument("--gait-max-frequency", type=float, default=2.0)
    parser.add_argument("--gait-duty-factor", type=float, help="stance fraction; default .75 for walk, .6 otherwise")
    parser.add_argument("--gait", choices=("trot", "bound", "pace", "walk"),
                        help="enable phase actor, contact tracking, and lateral/yaw penalties; requires --no-imu")
    parser.add_argument("--gait-phase-offsets", type=float, nargs=4, help="cycle offsets in leg order 1-4")
    parser.add_argument("--symmetric-actions", action="store_true", help="two commands shared across gait pairs")
    parser.add_argument("--domain-randomization", action="store_true", help="enable domain randomization")
    parser.add_argument("--domain-profile", choices=("mild", "aggressive"),
                        help="randomization ranges; defaults to mild, or the resumed profile")
    parser.add_argument("--domain-seed", type=int, default=1)
    parser.add_argument("--domain-count", type=int, default=512)
    parser.add_argument("--solver-iterations", type=int, default=8)
    parser.add_argument("--line-search-iterations", type=int, default=8)
    parser.add_argument("--episode-seconds", type=float, default=10.)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", type=Path, help="warm start networks/normalizer; optimizer is restarted")
    parser.add_argument("--skip-eval", action="store_true", help="save at eval intervals without evaluation rollouts")
    args = parser.parse_args()
    if args.domain_profile and not args.domain_randomization:
        parser.error("--domain-profile requires --domain-randomization")
    for key in ("steps", "num_envs", "batch_size", "minibatches", "unroll_length", "evals", "eval_envs", "critic_width"):
        if getattr(args, key) < 1:
            parser.error(f"{key} must be positive")
    if args.batch_size * args.minibatches % args.num_envs:
        parser.error("batch-size * minibatches must be divisible by num-envs")
    if not 0 < args.learning_rate < float("inf"):
        parser.error("learning-rate must be finite and positive")
    config = Config(model_variant=args.model_variant,
                    forward_limit=args.forward_limit, lateral_limit=0. if args.no_imu else args.lateral_limit,
                    yaw_limit=0. if args.no_imu else args.yaw_limit, simulation_dt=args.simulation_dt,
                    episode_seconds=args.episode_seconds,
                    collision_hull_vertices=args.collision_hull_vertices,
                    solver_iterations=args.solver_iterations,
                    line_search_iterations=args.line_search_iterations,
                    feet_only_contacts=args.feet_only, no_imu=args.no_imu,
                    gait_speed_scale=args.gait_speed_scale, gait_max_frequency=args.gait_max_frequency,
                    gait_duty_factor=args.gait_duty_factor if args.gait_duty_factor is not None else (.75 if args.gait == "walk" else .6),
                    gait_task=args.gait is not None, gait=args.gait or "trot",
                    gait_phase_offsets=args.gait_phase_offsets, symmetric_actions=args.symmetric_actions)
    restore_params = None
    previous_steps = 0
    network = {**NETWORK, "value_hidden_layer_sizes": (args.critic_width,) * 3}
    if args.resume:
        payload, config = load_checkpoint(args.resume)
        restore_params, previous_steps = payload["params"], payload["steps"]
        network = payload["network"]
        print("Warm start: using the checkpoint's task, physics, and networks; optimizer restarts.", flush=True)
    if args.domain_randomization:
        config = replace(config, domain_randomization=True, domain_seed=args.domain_seed,
                         domain_count=args.domain_count,
                         domain_profile=args.domain_profile or config.domain_profile)
        if restore_params is not None:
            restore_params = expand_critic(restore_params, config.observation_sizes["critic"])
    output = args.output or Path(__file__).parent / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S")
    output.mkdir(parents=True, exist_ok=False)
    versions = {name: importlib.metadata.version(name) for name in ("mujoco", "mujoco-mjx", "brax", "jax", "flax", "optax")}
    (output / "config.json").write_text(json.dumps({"environment": asdict(config), "network": network, "rewards": reward_weights(config),
        "arguments": vars(args), "versions": versions}, default=str, indent=2) + "\n")
    print(f"Devices: {jax.devices()}\nRun: {output.resolve()}", flush=True)
    eval_env = None
    if config.domain_randomization:
        from randomization import get_profile
        from randomized_environment import RandomizedQuadruped
        (output / "randomization.json").write_text(json.dumps(get_profile(config.domain_profile), indent=2) + "\n")
        print(f"Preparing {config.domain_count} physical domains and 64 held-out evaluation domains...", flush=True)
        env = RandomizedQuadruped(config)
        eval_env = RandomizedQuadruped(replace(config, domain_seed=config.domain_seed + 10000, domain_count=64))
        env.save_bank(output / "training-domains.npz")
        eval_env.save_bank(output / "evaluation-domains.npz")
    else:
        env = Quadruped(config)
    if config.no_imu:
        (output / "pendulum.json").write_text(json.dumps(env.pendulum, indent=2) + "\n")
        print(f"Rigid-leg natural frequency: {env.natural_hz:.4f} Hz; domain randomization: {config.domain_randomization}.", flush=True)
    print(f"Actor {env.observation_size['actor']} / critic {env.observation_size['critic']} inputs; "
          f"{env.action_size} actions; {config.substeps} physics substeps per action.", flush=True)
    start = time.monotonic()

    def progress(steps, metrics):
        record = {"steps": int(steps) + previous_steps, "wall_seconds": time.monotonic() - start,
                  **{key: float(value) for key, value in metrics.items()}}
        with (output / "metrics.jsonl").open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        selected = {k: round(v, 4) for k, v in record.items() if k in (
            "steps", "wall_seconds", "eval/episode_reward", "eval/avg_episode_length", "training/sps",
            "training/episode_reward", "training/loss")}
        print(json.dumps(selected), flush=True)

    def checkpoint(steps, make_policy, params):
        del make_policy
        steps = int(steps) + previous_steps
        save_checkpoint(output / "latest.pkl", params, config, steps, network)
        if steps > previous_steps:
            save_checkpoint(output / f"policy-{steps:010d}.pkl", params, config, steps, network)
        print(f"Saved {steps:,} steps -> {output / 'latest.pkl'}", flush=True)

    ppo.train(
        environment=env, num_timesteps=args.steps, num_envs=args.num_envs,
        episode_length=config.episode_steps, wrap_env_fn=wrap_for_training,
        learning_rate=args.learning_rate, entropy_cost=0.01, discounting=0.99,
        unroll_length=args.unroll_length, batch_size=args.batch_size,
        num_minibatches=args.minibatches, num_updates_per_batch=4,
        normalize_observations=True, reward_scaling=1.0,
        clipping_epsilon=0.2, gae_lambda=0.95, max_grad_norm=1.0,
        network_factory=partial(network_factory, **network), seed=args.seed,
        num_evals=args.evals, num_eval_envs=args.eval_envs, deterministic_eval=True,
        eval_env=eval_env,
        progress_fn=progress, policy_params_fn=checkpoint,
        restore_params=restore_params, run_evals=not args.skip_eval,
        # Per-epoch metrics avoid host callbacks that disable JAX's persistent cache.
        log_training_metrics=False,
    )
    print(f"Training finished. Play with: .venv/bin/python experiments/mujoco-rl/play.py {output / 'latest.pkl'}", flush=True)


if __name__ == "__main__":
    main()
