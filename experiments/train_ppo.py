"""Isolated worker entry point: python -m experiments.train_ppo --run-dir PATH."""
import argparse
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4
from config import FruitEnvConfig
from rl.experiment_store import RUNS, write_json
from rl.ppo_training import AGENTS, TrainingConfig, architecture_label, initial_status, train_run


def run_batch(directories, resume: bool = False) -> bool:
    """Train prepared runs in order; runs stopped while waiting are cancelled."""
    from rl.experiment_store import read_json
    ok = True
    for directory in directories:
        state = read_json(directory / "status.json")
        if (directory / "STOP").exists() and state["status"] == "queued":
            state.update(status="stopped", message="Cancelled before training started.")
            write_json(directory / "status.json", state)
            print(f"{directory.name}: cancelled", flush=True)
            continue
        print(f"{directory.name}: {'resuming' if resume else 'training'}", flush=True)
        train_run(directory, resume=resume)
        state = read_json(directory / "status.json")
        print(f"{directory.name}: {state['status']}: {state.get('message', '')}", flush=True)
        ok = ok and state["status"] != "failed"
    return ok

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, nargs="+",
                        help="Prepared run directories (worker mode); trained one after another")
    parser.add_argument("--resume", action="store_true",
                        help="Continue --run-dir runs from their last model.zip checkpoint")
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--evaluation-episodes", type=int, default=50)
    parser.add_argument("--agent", choices=AGENTS, default="ppo_mlp")
    parser.add_argument("--sensory-transform", choices=["log", "linear"], default="log",
                        help="Fixed odor transduction before the policy; 'linear' is the pre-fix ablation")
    parser.add_argument("--receptor-channels", type=int, default=0,
                        help="Observe N receptor channels per side (21 = larval ORN types); 0 = two odor values")
    parser.add_argument("--poison", action="store_true", help="Add a poisonous second source (needs channels)")
    parser.add_argument("--odor-similarity", type=float, default=0.0,
                        help="Cosine similarity of fruit and poison receptor profiles (0-1)")
    parser.add_argument("--poison-reward", type=float, default=FruitEnvConfig.poison_reward)
    args = parser.parse_args()
    directories = args.run_dir
    environment = FruitEnvConfig(seed=args.seed, receptor_channels=args.receptor_channels,
                                 poison_enabled=args.poison, odor_similarity=args.odor_similarity,
                                 poison_reward=args.poison_reward)
    if directories is None:
        settings = TrainingConfig(total_timesteps=args.steps, seed=args.seed,
                                  evaluation_episodes=args.evaluation_episodes,
                                  sensory_transform=args.sensory_transform, agent=args.agent)
        run_id = uuid4().hex
        directory = RUNS / run_id
        directory.mkdir(parents=True)
        write_json(directory / "config.json", {"agent": args.agent, "environment": asdict(environment),
                   "training": asdict(settings), "architecture": architecture_label(settings), "device": "cpu"})
        write_json(directory / "status.json", initial_status(run_id, settings))
        print(f"Run artifacts: {directory}", flush=True)
        directories = [directory]
    if not run_batch(directories, resume=args.resume):
        raise SystemExit(1)
