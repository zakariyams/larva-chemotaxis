"""Difficulty ladder for the odor-identity task (python -m experiments.odor_identity_ladder).

Rungs, each adding one change so a failure can be attributed:
  R0 original     two odor values, one fruit (today's task)
  R1 channels     21 receptor channels per side, one fruit (same task; must match R0)
  R2 poison       + poison with unrelated receptor profiles
  R3 similar      + poison profile at cosine similarity 0.8 to the fruit
  R4 very similar + poison profile at cosine similarity 0.95

Every learned agent is trained with the standard train_run (PPO settings, held-out
evaluation seeds). Two hand-coded references run on the same evaluation episodes:
  follower  the odor-follow rule (agents/odor_follow_agent.py on main) applied to
            the summed channels: it cannot tell the odors apart
  oracle    the same rule on the fruit's odor alone, read from privileged state:
            a navigation ceiling that needs no discrimination
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
import json
from pathlib import Path
from uuid import uuid4

import numpy as np

from config import FruitEnvConfig
from rl.experiment_store import RUNS, read_json, write_json
from rl.ppo_training import TrainingConfig, architecture_label, initial_status, train_run

RUNGS = {
    "R0 original": {},
    "R1 channels": {"receptor_channels": 21},
    "R2 poison": {"receptor_channels": 21, "poison_enabled": True, "odor_similarity": 0.0},
    "R3 similar": {"receptor_channels": 21, "poison_enabled": True, "odor_similarity": 0.8},
    "R4 very similar": {"receptor_channels": 21, "poison_enabled": True, "odor_similarity": 0.95},
}
AGENTS = ("ppo_mlp", "ppo_bio", "ppo_random_graph")
OUT = Path(__file__).resolve().parents[1] / "data" / "odor_identity"
FORWARD, TURN_LEFT, TURN_RIGHT = 0, 1, 2


def follow(left: float, right: float, memory: dict, deadband: float = 0.02) -> int:
    """The OdorFollowAgent rule (tropotaxis + klinokinesis), copied to keep this branch standalone."""
    total = left + right
    balance = (left - right) / total if total > 0 else 0.0
    toward = TURN_LEFT if balance >= 0 else TURN_RIGHT
    lost = memory.get("action") == FORWARD and memory.get("total") is not None and total < memory["total"]
    action = toward if lost or abs(balance) > deadband else FORWARD
    memory.update(action=action, total=total)
    return action


def evaluate_rule(env_config: FruitEnvConfig, seed: int, episodes: int, privileged: bool) -> dict:
    from environment import FruitEnv
    env = FruitEnv(replace(env_config, render_mode=None))
    outcomes = []
    for index in range(episodes):
        obs, _ = env.reset(seed=1_000_000_000 + seed * 1000 + index)   # train_run's held-out seeds
        memory: dict = {}
        info = {"target_reached": False, "poisoned": False}
        for _ in range(env_config.max_steps):
            if privileged:
                sensors = env.debug_state()["sensors"]          # fruit odor only, not the mixture
                left, right = sensors["left"], sensors["right"]
            elif env_config.receptor_channels:
                half = env_config.receptor_channels
                left, right = float(obs[:half].sum()), float(obs[half:].sum())
            else:
                left, right = float(obs[0]), float(obs[1])
            obs, _, terminated, truncated, info = env.step(follow(left, right, memory))
            if terminated or truncated:
                break
        outcomes.append("fruit" if info["target_reached"] else "poison" if info["poisoned"] else "timeout")
    env.close()
    return {key: outcomes.count(key) / episodes for key in ("fruit", "poison", "timeout")}


def prepare(rung: str, agent: str, seed: int, steps: int, episodes: int) -> Path:
    settings = TrainingConfig(total_timesteps=steps, seed=seed, evaluation_episodes=episodes, agent=agent)
    environment = FruitEnvConfig(seed=seed, **RUNGS[rung])
    run_id = uuid4().hex
    directory = RUNS / run_id
    directory.mkdir(parents=True)
    write_json(directory / "config.json", {"agent": agent, "rung": rung, "environment": asdict(environment),
               "training": asdict(settings), "architecture": architecture_label(settings), "device": "cpu"})
    write_json(directory / "status.json", initial_status(run_id, settings))
    return directory


def run_one(directory: str) -> str:
    train_run(Path(directory))
    return directory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", type=int, default=300_000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--rungs", nargs="+", default=list(RUNGS))
    parser.add_argument("--agents", nargs="+", default=list(AGENTS))
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(rung, agent, seed) for rung in args.rungs for agent in args.agents for seed in args.seeds]
    directories = {str(prepare(r, a, s, args.steps, args.episodes)): (r, a, s) for r, a, s in jobs}
    write_json(OUT / "manifest.json", {"steps": args.steps, "episodes": args.episodes,
                                       "runs": {d: list(job) for d, job in directories.items()}})
    print(f"{len(jobs)} runs, {args.workers} workers", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_one, d) for d in directories]
        for done, future in enumerate(as_completed(futures), 1):
            directory = future.result()
            rung, agent, seed = directories[directory]
            state = read_json(Path(directory) / "status.json")
            ev = state.get("evaluation", {}).get("ppo", {})
            print(f"[{done}/{len(jobs)}] {rung:16s} {agent:17s} seed {seed}: {state['status']} "
                  f"fruit {ev.get('success_rate')} poison {ev.get('poison_rate')} ({state['elapsed_seconds']}s)",
                  flush=True)

    results = {"steps": args.steps, "episodes": args.episodes, "learned": [], "rules": []}
    for directory, (rung, agent, seed) in directories.items():
        state = read_json(Path(directory) / "status.json")
        for policy, row in state.get("evaluation", {}).items():
            results["learned"].append({"rung": rung, "agent": agent, "seed": seed, "policy": policy,
                                       "fruit": row["success_rate"], "poison": row.get("poison_rate", 0.0),
                                       "timeout": row.get("timeout_rate")})
    for rung in args.rungs:
        for seed in args.seeds:
            config = FruitEnvConfig(seed=seed, **RUNGS[rung])
            for name, privileged in (("follower", False), ("oracle", True)):
                results["rules"].append({"rung": rung, "agent": name, "seed": seed,
                                         **evaluate_rule(config, seed, args.episodes, privileged)})
    (OUT / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    summarize(results)


def summarize(results: dict) -> None:
    rows = [r for r in results["learned"] if r["policy"] in ("ppo", "ppo_stochastic")] + \
           [{**r, "policy": "rule"} for r in results["rules"]]
    print(f"\nHeld-out outcome rates, mean over seeds ({results['episodes']} episodes each, "
          f"{results['steps']:,} training steps)")
    print(f"{'rung':16s} {'agent':17s} {'policy':15s} {'fruit':>14s} {'poison':>14s}")
    keys = dict.fromkeys((r["rung"], r["agent"], r["policy"]) for r in rows)
    for rung, agent, policy in keys:
        group = [r for r in rows if (r["rung"], r["agent"], r["policy"]) == (rung, agent, policy)]
        fruit, poison = np.array([g["fruit"] for g in group]), np.array([g["poison"] for g in group])
        print(f"{rung:16s} {agent:17s} {policy:15s} {fruit.mean():6.2f} ± {fruit.std():4.2f}  "
              f"{poison.mean():6.2f} ± {poison.std():4.2f}")


if __name__ == "__main__":
    main()
