"""Train matched PPO runs with raw ('linear') and log odor input, then compare.

    .venv\\Scripts\\python.exe -m experiments.compare_sensory --seeds 0 1 2

Each run is a normal saved run under data/runs/, so it can be replayed from the
dashboard's agent picker. Do not run while the dashboard is training.
"""
import argparse
from dataclasses import asdict
from uuid import uuid4

import numpy as np

from config import FruitEnvConfig
from rl.experiment_store import RUNS, ROOT, read_json, write_json
from rl.ppo_training import AGENTS, TrainingConfig, architecture_label, initial_status, train_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--evaluation-episodes", type=int, default=100)
    parser.add_argument("--transforms", nargs="+", default=["linear", "log"], choices=["linear", "log"])
    parser.add_argument("--agent", choices=AGENTS, default="ppo_mlp")
    parser.add_argument("--experiment", default="scratch",
                        help="Label grouping this run with related runs (see experiments.runs)")
    args = parser.parse_args()
    rows = []
    for transform in args.transforms:
        for seed in args.seeds:
            settings = TrainingConfig(total_timesteps=args.steps, seed=seed,
                                      evaluation_episodes=args.evaluation_episodes, sensory_transform=transform,
                                      agent=args.agent)
            run_id = uuid4().hex
            directory = RUNS / run_id
            directory.mkdir(parents=True)
            write_json(directory / "config.json", {"experiment": args.experiment, "agent": args.agent, "environment": asdict(FruitEnvConfig(seed=seed)),
                       "training": asdict(settings), "architecture": architecture_label(settings), "device": "cpu",
                       "note": "experiments.compare_sensory"})
            write_json(directory / "status.json", initial_status(run_id, settings))
            print(f"[{transform} seed {seed}] training {run_id} ...", flush=True)
            train_run(directory)
            state = read_json(directory / "status.json")
            if state["status"] != "completed":
                print(f"  {state['status']}: {state.get('message')}", flush=True)
                continue
            ev = state["evaluation"]
            row = {"transform": transform, "seed": seed, "run_id": run_id,
                   "most_likely": ev["ppo"]["success_rate"], "sampled": ev["ppo_stochastic"]["success_rate"],
                   "random": ev["random"]["success_rate"]}
            rows.append(row)
            print(f"  success: most-likely {row['most_likely']:.0%} | sampled {row['sampled']:.0%} | random {row['random']:.0%}", flush=True)
    print("\nSummary (held-out success rate, mean over seeds [min-max])")
    for transform in args.transforms:
        group = [r for r in rows if r["transform"] == transform]
        if not group:
            continue
        cells = []
        for key in ("most_likely", "sampled", "random"):
            values = [r[key] for r in group]
            cells.append(f"{key} {np.mean(values):.0%} [{min(values):.0%}-{max(values):.0%}]")
        print(f"  {transform:6} n={len(group)}  " + "  ".join(cells))
    report = ROOT / "data" / "runtime" / "sensory_comparison.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    write_json(report, {"steps": args.steps, "evaluation_episodes": args.evaluation_episodes, "runs": rows})
    print(f"\nReport: {report}")


if __name__ == "__main__":
    main()
