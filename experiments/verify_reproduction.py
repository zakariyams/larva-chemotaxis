"""Check that the current code reproduces the saved runs exactly (no files are changed).

    .venv\\Scripts\\python.exe -m experiments.verify_reproduction                     # report runs, full check
    .venv\\Scripts\\python.exe -m experiments.verify_reproduction --episodes 5 --train-steps 4096   # quick
    .venv\\Scripts\\python.exe -m experiments.verify_reproduction --experiments tune_ppo_mlp --train-steps 0

Two checks per completed run:

* evaluation: reload the saved model.zip and replay its held-out test episodes
  (greedy, sampled and random) with rl.evaluation. Every episode's steps, reward
  and outcome must equal the one recorded in the run's evaluation.json.
* training: rebuild the model from the run's config.json and train it from
  scratch for the first ``--train-steps`` steps (the full budget is kept, so
  learning-rate and exploration schedules are unchanged). Every training
  episode completed by then must equal the matching row of episodes.csv.

Default experiments are the ones in the report: the final runs and the
confirmation runs of the tuned configurations. Exit code 1 on any mismatch.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from dataclasses import replace

from environment import env_config_from_dict
from rl.config import training_config_from_dict
from rl.evaluation import RUN_POLICIES, evaluate_model
from rl.models import build_model, load_model
from rl.storage import load_runs, read_json

REPORT_EXPERIMENTS = ("final_r2", "tune_ppo_mlp_confirm", "tune_dqn_mlp_confirm", "tune_connectome_confirm")
EPISODE_KEYS = ("policy", "seed", "reward", "steps", "success", "poisoned")
TRAINING_KEYS = ("timesteps", "reward", "steps", "success", "poisoned")


def replay_training(settings, env_config, steps: int) -> list[dict]:
    """Training episodes completed in the first ``steps`` steps, built exactly as rl.training builds them."""
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.monitor import Monitor
    from environment import FruitEnv

    env = Monitor(FruitEnv(replace(env_config, seed=settings.seed)), info_keywords=("target_reached", "poisoned"))
    model = build_model(env, settings)
    rows = []

    class Record(BaseCallback):
        def _on_step(self):
            for info in self.locals["infos"]:
                if "episode" in info:
                    rows.append({"timesteps": self.num_timesteps, "reward": float(info["episode"]["r"]),
                                 "steps": int(info["episode"]["l"]),
                                 "success": bool(info["episode"]["target_reached"]),
                                 "poisoned": bool(info["episode"]["poisoned"])})
            return self.num_timesteps < steps   # stop early; the full budget keeps the schedules

    try:
        model.learn(total_timesteps=settings.total_timesteps, callback=Record())
    finally:
        env.close()
    return rows


def recorded_training(directory, steps: int) -> list[dict]:
    with (directory / "episodes.csv").open(newline="", encoding="utf-8") as file:
        return [{"timesteps": int(r["timesteps"]), "reward": float(r["reward"]), "steps": int(r["steps"]),
                 "success": r["success"] == "True", "poisoned": r.get("poisoned") == "True"}
                for r in csv.DictReader(file) if int(r["timesteps"]) <= steps]


def first_difference(expected: list[dict], actual: list[dict], keys) -> str | None:
    """None when both lists agree on ``keys``, else a description of the first mismatch."""
    for index, (want, got) in enumerate(zip(expected, actual)):
        if any(want[key] != got[key] for key in keys):
            return f"#{index}: recorded {[want[k] for k in keys]}, replayed {[got[k] for k in keys]}"
    if len(expected) != len(actual):
        return f"recorded {len(expected)} episodes, replayed {len(actual)}"
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiments", nargs="+", default=list(REPORT_EXPERIMENTS))
    parser.add_argument("--agent", help="Only runs of this agent")
    parser.add_argument("--episodes", type=int, help="Held-out episodes to replay per run (default: all)")
    parser.add_argument("--train-steps", type=int, default=20_000,
                        help="Training steps to re-run per run (0 skips the training check)")
    args = parser.parse_args()

    import torch
    torch.set_num_threads(1)   # as in rl.training: results are only bitwise stable single-threaded

    runs = [r for r in load_runs() if r["experiment"] in args.experiments and r["status"] == "completed"
            and (args.agent is None or r["agent"] == args.agent)]
    if not runs:
        raise SystemExit(f"No completed runs in {args.experiments}.")
    failures = 0
    for run in runs:
        directory, started = run["directory"], time.monotonic()
        manifest = read_json(directory / "config.json")
        settings = training_config_from_dict(manifest["training"])
        env_config = env_config_from_dict(manifest["environment"])
        episodes = min(args.episodes or settings.evaluation_episodes, settings.evaluation_episodes)
        expected = read_json(directory / "evaluation.json")["episodes"][:episodes * len(RUN_POLICIES)]
        model = load_model(directory / "model.zip", settings.agent)
        problems = []
        problem = first_difference(expected, evaluate_model(model, env_config, settings.seed, episodes), EPISODE_KEYS)
        if problem:
            problems.append(f"evaluation {problem}")
        if args.train_steps:
            problem = first_difference(recorded_training(directory, args.train_steps),
                                       replay_training(settings, env_config, args.train_steps), TRAINING_KEYS)
            if problem:
                problems.append(f"training {problem}")
        failures += bool(problems)
        print(f"{'FAIL' if problems else 'ok  '} {run['experiment']:<24} {run['agent']:<17} seed {run['seed']:<4} "
              f"{run['id'][:8]}  ({time.monotonic() - started:.0f} s)", flush=True)
        for problem in problems:
            print(f"     {problem}", flush=True)
    print(f"\n{len(runs) - failures}/{len(runs)} runs reproduced "
          f"({args.episodes or 'all'} test episodes, {args.train_steps:,} training steps).")
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
