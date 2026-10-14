"""Score the hand-coded odor follower on the same held-out episodes as saved runs.

    .venv\\Scripts\\python.exe -m experiments.evaluate_baselines                       # every completed run
    .venv\\Scripts\\python.exe -m experiments.evaluate_baselines --experiment mlp_log
    .venv\\Scripts\\python.exe -m experiments.evaluate_baselines --agent ppo_mlp --deadband 0.03

For each completed run the rule (agents/odor_follow_agent.py) plays that run's
arena and exact evaluation seeds, so every row is a paired comparison with the
run's greedy, sampled and random results. Nothing in data/runs/ is modified; the
table is also written to data/runtime/baseline_comparison.json.
"""
import argparse
from collections import defaultdict

import numpy as np

from agents.odor_follow_agent import OdorFollowAgent
from config import FruitEnvConfig
from environment import FruitEnv
from experiments.runs import load_runs
from rl.experiment_store import ROOT, read_json, write_json
from rl.ppo_training import evaluation_seed

POLICIES = (("ppo", "greedy"), ("ppo_stochastic", "sampled"), ("random", "random"), ("odor_rule", "rule"))


def evaluate_rule(environment: dict, training_seed: int, episodes: int, deadband: float) -> dict:
    """Same summary fields as a run's evaluation.json entries."""
    env = FruitEnv(FruitEnvConfig(**{**environment, "render_mode": None}))
    agent = OdorFollowAgent(deadband)
    rows = []
    try:
        for index in range(episodes):
            obs, _ = env.reset(seed=evaluation_seed(training_seed, index))
            agent.reset()
            reward_sum = 0.0
            for step in range(1, env.config.max_steps + 1):
                obs, reward, terminated, truncated, info = env.step(agent.act(obs))
                reward_sum += reward
                if terminated or truncated:
                    break
            rows.append((info["target_reached"], reward_sum, step, info["poisoned"]))
    finally:
        env.close()
    successes = [steps for success, _, steps, _ in rows if success]
    return {"episodes": len(rows), "success_rate": float(np.mean([r[0] for r in rows])),
            "poison_rate": float(np.mean([r[3] for r in rows])),
            "timeout_rate": float(np.mean([not (r[0] or r[3]) for r in rows])),
            "mean_reward": float(np.mean([r[1] for r in rows])), "mean_steps": float(np.mean([r[2] for r in rows])),
            "successful_mean_steps": float(np.mean(successes)) if successes else None}


def cell(summary: dict | None) -> str:
    return f"{summary['success_rate']:>4.0%} {summary['mean_steps']:>5.1f}" if summary else f"{'-':>4} {'-':>5}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", help="Only runs with this label")
    parser.add_argument("--agent", help="Only runs of this agent")
    parser.add_argument("--deadband", type=float, default=OdorFollowAgent().deadband,
                        help="Rule's left/right balance threshold (see agents/odor_follow_agent.py)")
    args = parser.parse_args()

    runs = [run for run in load_runs() if run["status"] == "completed" and run["evaluation"]
            and (args.experiment is None or run["experiment"] == args.experiment)
            and (args.agent is None or run["agent"] == args.agent)]
    if not runs:
        raise SystemExit("No matching completed runs.")

    cache: dict[tuple, dict] = {}
    rows = []
    for run in runs:
        manifest = read_json(run["directory"] / "config.json")
        environment, episodes = manifest["environment"], run["evaluation"]["random"]["episodes"]
        # Runs that share arena, seed and episode count share the rule's result.
        key = (tuple(sorted(environment.items())), run["seed"], episodes)
        if key not in cache:
            cache[key] = evaluate_rule(environment, run["seed"], episodes, args.deadband)
        rows.append({**{k: run[k] for k in ("id", "experiment", "agent", "odor", "seed")},
                     "evaluation": {**run["evaluation"], "odor_rule": cache[key]}})

    print("success rate and mean episode length (steps, max 200) on each run's held-out episodes")
    print(f"  {'id':8}  {'agent':16} {'odor':6} {'seed':>4}  " + "  ".join(f"{name:>10}" for _, name in POLICIES))
    groups = defaultdict(list)
    for row in rows:
        groups[(row["experiment"], row["agent"], row["odor"])].append(row)
    for (experiment, agent, odor), members in groups.items():
        print(f"\n{experiment}")
        for row in members:
            print(f"  {row['id'][:8]}  {agent:16} {odor:6} {row['seed']!s:>4}  "
                  + "  ".join(cell(row["evaluation"].get(key)) for key, _ in POLICIES))
        averages = []
        for key, _ in POLICIES:
            values = [row["evaluation"][key] for row in members if key in row["evaluation"]]
            averages.append(cell({"success_rate": np.mean([v["success_rate"] for v in values]),
                                  "mean_steps": np.mean([v["mean_steps"] for v in values])}) if values else cell(None))
        print(f"  {'mean':8}  {'':16} {'':6} {'':>4}  " + "  ".join(averages))
    print("\ngreedy = most-likely action, sampled = PPO sampling / DQN epsilon-greedy, "
          f"rule = hand-coded odor follower (deadband {args.deadband}).")

    report = ROOT / "data" / "runtime" / "baseline_comparison.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    write_json(report, {"deadband": args.deadband, "runs": rows})
    print(f"Report: {report}")


if __name__ == "__main__":
    main()
