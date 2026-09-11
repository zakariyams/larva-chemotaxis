"""Reproducible PPO training with immutable configuration and held-out evaluation."""
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
import csv
import hashlib
import math
import os
import platform
import time
import traceback

import numpy as np

from config import FruitEnvConfig
from rl.experiment_store import read_json, write_json
from rl.sensory import SENSORY_TRANSFORMS, features_extractor_kwargs

EVALUATION_POLICIES = ("ppo", "ppo_stochastic", "random")
# Agents differ only in the actor network; environment, sensory stage, critic,
# rewards, PPO settings, budget and evaluation are identical.
AGENTS = ("ppo_mlp", "ppo_bio", "ppo_random_graph")
CONNECTOME_AGENTS = {"ppo_bio": "bio", "ppo_random_graph": "random"}


@dataclass(frozen=True)
class TrainingConfig:
    total_timesteps: int = 100_000
    seed: int = 42
    evaluation_episodes: int = 50
    learning_rate: float = 0.0003
    n_steps: int = 1024
    batch_size: int = 64
    n_epochs: int = 10
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.01
    # Fixed, parameter-free sensory stage applied before any policy network.
    sensory_transform: str = "log"
    agent: str = "ppo_mlp"
    # Connectome agents: recurrent settling iterations per environment step (no memory across steps).
    settle_steps: int = 4

    def __post_init__(self):
        if not 0 <= self.seed < 1_000_000:
            raise ValueError("Training seed must be between 0 and 999999.")
        if not 1 <= self.total_timesteps <= 10_000_000:
            raise ValueError("Training budget must be 1–10000000 steps.")
        if not 1 <= self.evaluation_episodes <= 1000:
            raise ValueError("Evaluation must contain 1–1000 episodes.")
        if self.n_steps < 2 or self.batch_size < 2 or self.n_steps % self.batch_size:
            raise ValueError("Rollout size must be divisible by batch size (both >= 2).")
        if self.sensory_transform not in SENSORY_TRANSFORMS:
            raise ValueError(f"Sensory transform must be one of {SENSORY_TRANSFORMS}.")
        if self.agent not in AGENTS:
            raise ValueError(f"Agent must be one of {AGENTS}.")
        if not 1 <= self.settle_steps <= 20:
            raise ValueError("settle_steps must be 1-20.")


def architecture_label(config: TrainingConfig) -> str:
    sensory = "log-odor sensory stage" if config.sensory_transform == "log" else "linear odor input"
    if config.agent == "ppo_bio":
        actor = (f"Berck 2016 larval antennal-lobe actor (140 neurons, real edges, Dale signs, "
                 f"{config.settle_steps} settling steps, PN readout)")
    elif config.agent == "ppo_random_graph":
        actor = (f"degree-preserving shuffled antennal-lobe actor (graph seed {config.seed}, "
                 f"{config.settle_steps} settling steps, PN readout)")
    else:
        return f"MlpPolicy: {sensory}; separate 64x64 Tanh actor and critic"
    return f"{actor}; {sensory}; 64x64 Tanh MLP critic"


def connectome_policy(config: TrainingConfig):
    """Policy class and kwargs for a connectome agent. The shuffle seed is the training seed."""
    from connectome.graph import build_graph
    from connectome.policy import ConnectomePolicy

    graph = build_graph(CONNECTOME_AGENTS[config.agent], seed=config.seed)
    return ConnectomePolicy, {"graph": graph, "settle_steps": config.settle_steps}


def build_model(env, config: TrainingConfig, *, policy="MlpPolicy", policy_kwargs=None):
    """Inject a future graph policy here without changing the PPO algorithm.

    The configured sensory stage is added to any supplied ``policy_kwargs`` unless
    the caller sets ``features_extractor_class`` explicitly, so connectome and
    randomized policies receive exactly the same transformed odor input.
    """
    from stable_baselines3 import PPO
    options = asdict(config)
    for key in ("total_timesteps", "evaluation_episodes", "sensory_transform", "agent", "settle_steps"):
        options.pop(key)
    if config.agent in CONNECTOME_AGENTS and policy == "MlpPolicy" and policy_kwargs is None:
        policy, policy_kwargs = connectome_policy(config)
    kwargs = dict(policy_kwargs) if policy_kwargs is not None else {"net_arch": {"pi": [64, 64], "vf": [64, 64]}}
    for key, value in features_extractor_kwargs(config.sensory_transform).items():
        kwargs.setdefault(key, value)
    return PPO(policy, env, device="cpu", verbose=0, policy_kwargs=kwargs, **options)


def train_run(directory: Path) -> None:
    """All failures are persisted, including dependency/import failures."""
    state = read_json(directory / "status.json")
    started = time.monotonic()
    env = None

    def publish(**updates):
        state.update(updates, elapsed_seconds=round(time.monotonic() - started, 1))
        write_json(directory / "status.json", state)

    try:
        # Publish worker ownership before heavyweight imports, allowing another
        # API server to observe this run without assuming it has been abandoned.
        publish(worker_pid=os.getpid())
        import torch
        from stable_baselines3.common.callbacks import BaseCallback
        from stable_baselines3.common.monitor import Monitor
        from environment import FruitEnv

        torch.set_num_threads(1)
        manifest = read_json(directory / "config.json")
        settings = TrainingConfig(**manifest["training"])
        env_config = FruitEnvConfig(**manifest["environment"])
        if env_config.observation_mode != "odor":
            raise ValueError("The baseline requires odor observations; position debug is excluded.")
        write_json(directory / "versions.json", {
            "python": platform.python_version(), "platform": platform.platform(),
            **{name: version(name) for name in ("stable-baselines3", "torch", "gymnasium", "numpy")},
            "source_sha256": {str(path.relative_to(Path(__file__).resolve().parents[1])):
                              hashlib.sha256(path.read_bytes()).hexdigest()
                              for path in [Path(__file__), Path(__file__).resolve().parents[1] / "environment" / "fruit_env.py",
                                           Path(__file__).resolve().parents[1] / "environment" / "odor.py",
                                           Path(__file__).resolve().parents[1] / "config.py"]},
        })
        env = Monitor(FruitEnv(replace(env_config, seed=settings.seed, render_mode=None)),
                      info_keywords=("target_reached",))
        model = build_model(env, settings)
        episode_rows = []

        class Progress(BaseCallback):
            def _on_step(self):
                for info in self.locals["infos"]:
                    if "episode" in info:
                        episode = info["episode"]
                        row = {"episode": len(episode_rows) + 1, "timesteps": self.num_timesteps,
                               "reward": float(episode["r"]), "steps": int(episode["l"]),
                               "success": bool(episode["target_reached"])}
                        episode_rows.append(row)
                        with (directory / "episodes.csv").open("a", newline="", encoding="utf-8") as file:
                            writer = csv.DictWriter(file, fieldnames=list(row))
                            if len(episode_rows) == 1:
                                writer.writeheader()
                            writer.writerow(row)
                if self.num_timesteps % 256 == 0:
                    recent = episode_rows[-100:]
                    publish(timesteps=self.num_timesteps, episodes=len(episode_rows),
                            recent_success_rate=float(np.mean([r["success"] for r in recent])) if recent else None,
                            recent_mean_reward=float(np.mean([r["reward"] for r in recent])) if recent else None,
                            history=episode_rows[-100:])
                return not (directory / "STOP").exists()

        actual_budget = math.ceil(settings.total_timesteps / settings.n_steps) * settings.n_steps
        publish(status="training", planned_timesteps=actual_budget,
                parameter_count=sum(p.numel() for p in model.policy.parameters()))
        model.learn(total_timesteps=settings.total_timesteps, callback=Progress())
        model.save(str(directory / "model.zip"))
        publish(timesteps=model.num_timesteps, episodes=len(episode_rows), history=episode_rows[-100:],
                checkpoint=True,
                recent_success_rate=float(np.mean([r["success"] for r in episode_rows[-100:]])) if episode_rows else None,
                recent_mean_reward=float(np.mean([r["reward"] for r in episode_rows[-100:]])) if episode_rows else None)
        if (directory / "STOP").exists():
            publish(status="stopped", message="Stopped by user. Last trained policy saved; evaluation not completed.")
            return

        publish(status="evaluating", evaluation_done=0)
        results = []
        evaluation_env = FruitEnv(replace(env_config, render_mode=None))
        try:
            for index in range(settings.evaluation_episodes):
                if (directory / "STOP").exists():
                    publish(status="stopped", message="Evaluation stopped. Checkpoint retained.")
                    return
                # A separate explicit seed namespace; never used for training resets.
                eval_seed = 1_000_000_000 + settings.seed * 1000 + index
                for label in EVALUATION_POLICIES:
                    obs, _ = evaluation_env.reset(seed=eval_seed)
                    rng = np.random.default_rng(eval_seed + 1)
                    # Sampled PPO actions draw from torch's generator; reseed per episode.
                    torch.manual_seed(eval_seed + 2)
                    reward_sum = 0.0
                    for step in range(1, env_config.max_steps + 1):
                        if label == "ppo":
                            action, _ = model.predict(obs, deterministic=True)
                        elif label == "ppo_stochastic":
                            action, _ = model.predict(obs, deterministic=False)
                        else:
                            action = rng.integers(3)
                        obs, reward, terminated, truncated, _ = evaluation_env.step(int(action))
                        reward_sum += reward
                        if terminated or truncated:
                            break
                    results.append({"policy": label, "seed": eval_seed, "reward": reward_sum,
                                    "steps": step, "success": terminated})
                publish(evaluation_done=index + 1)
        finally:
            evaluation_env.close()
        summary = {}
        for label in EVALUATION_POLICIES:
            rows = [r for r in results if r["policy"] == label]
            successes = [r["steps"] for r in rows if r["success"]]
            summary[label] = {"episodes": len(rows), "success_rate": float(np.mean([r["success"] for r in rows])),
                              "mean_reward": float(np.mean([r["reward"] for r in rows])),
                              "mean_steps": float(np.mean([r["steps"] for r in rows])),
                              "successful_mean_steps": float(np.mean(successes)) if successes else None}
        write_json(directory / "evaluation.json", {"summary": summary, "episodes": results})
        publish(status="completed", evaluation=summary, message="Training and held-out evaluation completed.")
    except Exception as exc:
        (directory / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
        publish(status="failed", message=f"{type(exc).__name__}: {exc}")
    finally:
        if env is not None:
            env.close()


def initial_status(run_id: str, settings: TrainingConfig) -> dict:
    return {"id": run_id, "status": "queued", "created_at": datetime.now(timezone.utc).isoformat(),
            "timesteps": 0, "planned_timesteps": math.ceil(settings.total_timesteps / settings.n_steps) * settings.n_steps,
            "episodes": 0, "elapsed_seconds": 0, "checkpoint": False, "history": [],
            "evaluation_done": 0, "evaluation_episodes": settings.evaluation_episodes}
