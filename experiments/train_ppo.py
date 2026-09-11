"""Isolated worker entry point: python -m experiments.train_ppo --run-dir PATH."""
import argparse
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4
from config import FruitEnvConfig
from rl.experiment_store import RUNS, write_json
from rl.ppo_training import TrainingConfig, initial_status, train_run

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, help="Existing prepared run directory (worker mode)")
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--evaluation-episodes", type=int, default=50)
    args = parser.parse_args()
    directory = args.run_dir
    if directory is None:
        settings = TrainingConfig(total_timesteps=args.steps, seed=args.seed,
                                  evaluation_episodes=args.evaluation_episodes)
        run_id = uuid4().hex
        directory = RUNS / run_id
        directory.mkdir(parents=True)
        write_json(directory / "config.json", {"environment": asdict(FruitEnvConfig(seed=args.seed)),
                   "training": asdict(settings), "architecture": "MlpPolicy: separate 64x64 Tanh actor and critic", "device": "cpu"})
        write_json(directory / "status.json", initial_status(run_id, settings))
        print(f"Run artifacts: {directory}", flush=True)
    train_run(directory)
    from rl.experiment_store import read_json
    state = read_json(directory / "status.json")
    print(f"{state['status']}: {state.get('message', '')}", flush=True)
    if state["status"] == "failed":
        raise SystemExit(1)
