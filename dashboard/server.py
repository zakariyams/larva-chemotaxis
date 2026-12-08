"""Read-only dashboard: episodes come directly from the current Python simulation.

Run with ``python -m dashboard``. No training, run deletion, or environment
mutation endpoints are exposed. The browser only animates recorded states.
"""
from __future__ import annotations

import csv
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from agents import InformedFollowAgent, OdorFollowAgent, RandomAgent, TrainedAgent
from environment import FruitEnv, FruitEnvConfig, env_config_from_dict
from environment.receptors import RECEPTOR_TYPES
from rl.config import AGENTS
from rl.evaluation import evaluation_seed
from rl.storage import RESULTS, load_runs, read_json

STATIC = Path(__file__).with_name("static")
REPORT = RESULTS / "final_r2+tune_connectome_confirm+tune_ppo_mlp_confirm+tune_dqn_mlp_confirm"
NAMES = {"informed_rule": "Informed rule", "odor_rule": "Odor rule", "random": "Random agent",
         "ppo_mlp": "PPO · MLP", "ppo_bio": "PPO · Bio connectome",
         "ppo_random_graph": "PPO · Random connectome", "dqn_mlp": "DQN · MLP"}
# TrainedAgent uses process-global NumPy / Torch RNGs. Serialize complete episodes
# and restore their states, so concurrent visitors cannot change one another's trace.
REPLAY_LOCK = Lock()
app = FastAPI(title="Fruit Fly Navigation Lab", version="1.0.0")


def available_runs() -> list[dict]:
    return [run for run in load_runs() if run["status"] == "completed"
            and run["agent"] in AGENTS and (run["directory"] / "model.zip").is_file()]


@app.get("/api/catalog")
def catalog():
    runs = available_runs()
    return {"agents": [{"id": key, "label": name,
                         "available": key not in AGENTS or any(r["agent"] == key for r in runs)}
                        for key, name in NAMES.items()],
            "runs": [{key: run[key] for key in ("id", "agent", "seed", "experiment", "timesteps")}
                     for run in runs],
            "defaults": asdict(FruitEnvConfig()), "receptors": RECEPTOR_TYPES}


def record_episode(env: FruitEnv, agent, seed: int) -> dict:
    """Observe each state once, including the observation already returned by step.

    Never call private observation methods: doing so would consume extra noise
    draws and change the very episode being displayed.
    """
    observation, _ = env.reset(seed=seed)
    agent.reset(seed)
    total = 0.0
    frames = [{**env.world_state(), "observation": observation.tolist(),
               "action": None, "reward": 0.0, "total_reward": total}]
    while True:
        action = agent.act(observation)
        observation, reward, terminated, truncated, info = env.step(action)
        total += reward
        frames.append({**env.world_state(), "observation": observation.tolist(),
                       "action": action, "reward": reward, "total_reward": total})
        if terminated or truncated:
            break
    outcome = "fruit" if info["target_reached"] else "poison" if info["poisoned"] else "timeout"
    return {"frames": frames, "outcome": outcome, "seed": seed, "config": asdict(env.config)}


@lru_cache(maxsize=64)
def replay(agent_id: str, seed: int, episode: int, run_id: str | None, deterministic: bool) -> dict:
    import torch

    with REPLAY_LOCK:
        numpy_state = np.random.get_state()
        # Restore caller RNG state even when loading a checkpoint or inference fails.
        with torch.random.fork_rng(devices=[]):
            try:
                if agent_id in AGENTS:
                    run = next((r for r in available_runs() if r["id"] == run_id and r["agent"] == agent_id), None)
                    if run is None:
                        raise HTTPException(404, "No completed checkpoint for this agent. Train or restore a run first.")
                    manifest = read_json(run["directory"] / "config.json")
                    config = env_config_from_dict(manifest["environment"])
                    seed = manifest["training"]["seed"]
                    try:
                        agent = TrainedAgent.load(run["directory"] / "model.zip", agent_id, deterministic)
                    except (OSError, ValueError, RuntimeError) as error:
                        raise HTTPException(409, "The checkpoint could not be loaded; check its library versions.") from error
                else:
                    config = FruitEnvConfig(seed=seed, odor_profile_seed=seed)
                    agent = None
                env = FruitEnv(config)
                try:
                    if agent is None:
                        agent = {"random": RandomAgent, "odor_rule": OdorFollowAgent,
                                 "informed_rule": lambda: InformedFollowAgent.for_env(env)}[agent_id]()
                    result = record_episode(env, agent, evaluation_seed(seed, episode))
                    return {**result, "agent": agent_id, "training_seed": seed, "episode": episode,
                            "run_id": run_id, "deterministic": deterministic}
                finally:
                    env.close()
            finally:
                np.random.set_state(numpy_state)


@app.get("/api/replay")
def get_replay(agent: Literal["informed_rule", "odor_rule", "random", "ppo_mlp", "ppo_bio", "ppo_random_graph", "dqn_mlp"] = "informed_rule",
               seed: int = Query(100, ge=0, lt=1_000_000), episode: int = Query(0, ge=0, lt=1000),
               run_id: str | None = Query(None, pattern=r"^[a-zA-Z0-9_-]{1,80}$"), deterministic: bool = False):
    return replay(agent, seed, episode, run_id, deterministic)


@app.get("/api/results")
def results():
    return read_json(REPORT / "summary.json")


@app.get("/api/runs/{run_id}")
def run_details(run_id: str):
    run = next((run for run in available_runs() if run["id"] == run_id), None)
    if run is None:
        raise HTTPException(404, "Run not found.")
    curve = []
    path = run["directory"] / "episodes.csv"
    if path.is_file():
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        successes = []
        for row in rows:
            successes.append(int(row["success"] == "True"))
            curve.append([int(row["timesteps"]), sum(successes[-50:]) / min(50, len(successes))])
        stride = max(1, len(curve) // 300)
        curve = curve[::stride] + ([curve[-1]] if curve and (len(curve) - 1) % stride else [])
    return {"evaluation": run.get("evaluation", {}), "curve": curve}


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


# Mount only presentation assets, never the repository or saved model directories.
app.mount("/static", StaticFiles(directory=STATIC), name="static")
app.mount("/figures", StaticFiles(directory=REPORT), name="figures")
