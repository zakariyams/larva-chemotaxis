"""Reproducible training with immutable configuration and held-out evaluation.

PPO trains every architecture. The DQN baseline (rl/dqn.py) plugs into the same
training loop, checkpoints and evaluation; only model construction differs.
"""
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
from rl import dqn
from rl.dqn import DQN_AGENTS
from rl.experiment_store import read_json, replace_file, write_json
from rl.sensory import SENSORY_TRANSFORMS, arena_floor, features_extractor_kwargs

# Keys are historical: "ppo" is the trained policy's most-likely (greedy) action and
# "ppo_stochastic" its sampled action. For DQN, sampled means epsilon-greedy with
# the final exploration rate, since a Q-network has no action distribution.
EVALUATION_POLICIES = ("ppo", "ppo_stochastic", "random")
# PPO agents differ only in the actor network; environment, sensory stage, critic,
# rewards, PPO settings, budget and evaluation are identical.
AGENTS = ("ppo_mlp", "ppo_bio", "ppo_random_graph", "dqn_mlp")
CONNECTOME_AGENTS = {"ppo_bio": "bio", "ppo_random_graph": "random"}


def tie_odor_pair(environment: FruitEnvConfig, training_seed: int) -> FruitEnvConfig:
    """With receptor channels, draw the fruit/poison receptor profiles from the training seed.

    Each seed then learns a different odor pair, so a result is not about one
    particular pair. Set when a run is created and stored in its config.json, never
    derived at reset: resumed runs reset with another env seed. Arenas without
    channels are returned unchanged.
    """
    if not environment.receptor_channels:
        return environment
    return replace(environment, odor_profile_seed=training_seed)


def evaluation_seed(training_seed: int, index: int) -> int:
    """Held-out episode seed: a separate namespace never used for training resets."""
    return 1_000_000_000 + training_seed * 1000 + index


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
    # Connectome agents: standardize the projection-neuron readout per step before the
    # action layer (connectome/policy.py). Parameter-free; False is the pre-fix ablation.
    readout_norm: bool = True
    # Save model.zip at the first rollout end after every this many steps (0 = only at the end).
    checkpoint_every: int = 250_000
    # DQN only (agent dqn_mlp, see rl/dqn.py). Shares seed, gamma, batch_size and the budget
    # with PPO. SB3 defaults except where they assume million-step Atari budgets: the replay
    # buffer, warm-up, target update interval and exploration schedule are scaled to ~100k steps.
    dqn_learning_rate: float = 0.0001
    dqn_buffer_size: int = 100_000
    dqn_learning_starts: int = 1_000
    dqn_train_freq: int = 4
    dqn_target_update_interval: int = 1_000
    dqn_exploration_fraction: float = 0.2
    dqn_exploration_final_eps: float = 0.05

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
        if self.checkpoint_every < 0:
            raise ValueError("checkpoint_every cannot be negative.")
        dqn.validate(self)


def algorithm_class(agent: str):
    """SB3 algorithm that trains (and must load) checkpoints of ``agent``."""
    from stable_baselines3 import DQN, PPO
    return DQN if agent in DQN_AGENTS else PPO


def effective_budget(settings: TrainingConfig) -> int:
    """Steps actually collected: PPO rounds up to full rollouts, DQN to full train_freq chunks."""
    chunk = settings.dqn_train_freq if settings.agent in DQN_AGENTS else settings.n_steps
    return math.ceil(settings.total_timesteps / chunk) * chunk


def architecture_label(config: TrainingConfig) -> str:
    sensory = "log-odor sensory stage" if config.sensory_transform == "log" else "linear odor input"
    if config.agent in DQN_AGENTS:
        return f"DQN: {sensory}; {dqn.ARCHITECTURE}"
    if config.agent == "ppo_bio":
        actor = (f"Berck 2016 larval antennal-lobe actor (140 neurons, real edges, Dale signs, "
                 f"{config.settle_steps} settling steps, {readout(config)})")
    elif config.agent == "ppo_random_graph":
        actor = (f"degree-preserving shuffled antennal-lobe actor (graph seed {config.seed}, "
                 f"{config.settle_steps} settling steps, {readout(config)})")
    else:
        return f"MlpPolicy: {sensory}; separate 64x64 Tanh actor and critic"
    return f"{actor}; {sensory}; 64x64 Tanh MLP critic"


def readout(config: TrainingConfig) -> str:
    return "normalized PN readout" if config.readout_norm else "raw PN readout"


def connectome_policy(config: TrainingConfig):
    """Policy class and kwargs for a connectome agent. The shuffle seed is the training seed."""
    from connectome.graph import build_graph
    from connectome.policy import ConnectomePolicy

    graph = build_graph(CONNECTOME_AGENTS[config.agent], seed=config.seed)
    return ConnectomePolicy, {"graph": graph, "settle_steps": config.settle_steps,
                              "readout_norm": config.readout_norm}


def build_model(env, config: TrainingConfig, *, policy="MlpPolicy", policy_kwargs=None):
    """Inject a future graph policy here without changing the PPO algorithm.

    The configured sensory stage is added to any supplied ``policy_kwargs`` unless
    the caller sets ``features_extractor_class`` explicitly, so connectome and
    randomized policies receive exactly the same transformed odor input.
    """
    if config.agent in DQN_AGENTS:
        return dqn.build_dqn(env, config, policy_kwargs=policy_kwargs)
    from stable_baselines3 import PPO
    options = {key: value for key, value in asdict(config).items() if not key.startswith("dqn_")}
    for key in ("total_timesteps", "evaluation_episodes", "sensory_transform", "agent", "settle_steps",
                "readout_norm", "checkpoint_every"):
        options.pop(key)
    if config.agent in CONNECTOME_AGENTS and policy == "MlpPolicy" and policy_kwargs is None:
        policy, policy_kwargs = connectome_policy(config)
    kwargs = dict(policy_kwargs) if policy_kwargs is not None else {"net_arch": {"pi": [64, 64], "vf": [64, 64]}}
    if "features_extractor_class" not in kwargs:
        kwargs.update(features_extractor_kwargs(config.sensory_transform, arena_floor(env)))
    return PPO(policy, env, device="cpu", verbose=0, policy_kwargs=kwargs, **options)


EPISODE_FIELDS = ("episode", "timesteps", "reward", "steps", "success", "poisoned")


def save_checkpoint(model, directory: Path) -> None:
    """Write model.zip atomically so a crash mid-save never corrupts the last checkpoint."""
    partial = directory / "model.partial.zip"
    model.save(str(partial))
    replace_file(partial, directory / "model.zip")
    if hasattr(model, "save_replay_buffer"):   # DQN: resuming needs its experience too
        dqn.save_replay_buffer(model, directory)


def load_episode_rows(directory: Path, up_to_timestep: int) -> list[dict]:
    """Episodes logged up to a checkpoint; later rows belong to discarded training and are dropped."""
    path = directory / "episodes.csv"
    if not path.is_file():
        return []
    rows = []
    with path.open(newline="", encoding="utf-8") as file:
        for record in csv.DictReader(file):
            if record.get("success") not in ("True", "False") or int(record["timesteps"]) > up_to_timestep:
                continue
            rows.append({"episode": len(rows) + 1, "timesteps": int(record["timesteps"]),
                         "reward": float(record["reward"]), "steps": int(record["steps"]),
                         "success": record["success"] == "True",
                         "poisoned": record.get("poisoned") == "True"})
    partial = path.with_name("episodes.csv.tmp")
    with partial.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=EPISODE_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    replace_file(partial, path)
    return rows


def train_run(directory: Path, resume: bool = False) -> None:
    """All failures are persisted, including dependency/import failures.

    With ``resume``, training continues from the last model.zip checkpoint up to the
    planned budget, then evaluates as usual. Episode layouts after a resume use a
    fresh environment seed derived from (seed, checkpoint step), so a resumed run is
    not bitwise identical to an uninterrupted one.
    """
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
        actual_budget = effective_budget(settings)
        if resume and not (directory / "model.zip").is_file():
            raise ValueError("This run has no checkpoint to resume from.")
        if resume:
            model = algorithm_class(settings.agent).load(str(directory / "model.zip"), device="cpu")
            if settings.agent in DQN_AGENTS:
                dqn.load_replay_buffer(model, directory)
            start_step = int(model.num_timesteps)
            env_seed = int(np.random.SeedSequence([settings.seed, start_step]).generate_state(1)[0] % 2**31)
            env = Monitor(FruitEnv(replace(env_config, seed=env_seed, render_mode=None)),
                          info_keywords=("target_reached", "poisoned"))
            model.set_env(env)
            episode_rows = load_episode_rows(directory, start_step)
        else:
            env = Monitor(FruitEnv(replace(env_config, seed=settings.seed, render_mode=None)),
                          info_keywords=("target_reached", "poisoned"))
            model = build_model(env, settings)
            start_step = 0
            episode_rows = []
        last_checkpoint = {"step": start_step}

        class Progress(BaseCallback):
            def _on_step(self):
                for info in self.locals["infos"]:
                    if "episode" in info:
                        episode = info["episode"]
                        row = {"episode": len(episode_rows) + 1, "timesteps": self.num_timesteps,
                               "reward": float(episode["r"]), "steps": int(episode["l"]),
                               "success": bool(episode["target_reached"]),
                               "poisoned": bool(episode["poisoned"])}
                        episode_rows.append(row)
                        with (directory / "episodes.csv").open("a", newline="", encoding="utf-8") as file:
                            writer = csv.DictWriter(file, fieldnames=EPISODE_FIELDS)
                            if file.tell() == 0:   # new file (a resumed log already has its header)
                                writer.writeheader()
                            writer.writerow(row)
                if self.num_timesteps % 256 == 0:
                    recent = episode_rows[-100:]
                    publish(timesteps=self.num_timesteps, episodes=len(episode_rows),
                            recent_success_rate=float(np.mean([r["success"] for r in recent])) if recent else None,
                            recent_mean_reward=float(np.mean([r["reward"] for r in recent])) if recent else None,
                            history=episode_rows[-100:])
                return not (directory / "STOP").exists()

            def _on_rollout_end(self):
                every = settings.checkpoint_every
                if every and self.num_timesteps - last_checkpoint["step"] >= every:
                    save_checkpoint(self.model, directory)
                    last_checkpoint["step"] = self.num_timesteps
                    publish(checkpoint=True, checkpoint_timesteps=self.num_timesteps)

        resumed = {"resumed_from": start_step, "resume_count": state.get("resume_count", 0) + 1,
                   "message": f"Resumed from the checkpoint at {start_step:,} steps."} if resume else {}
        publish(status="training", planned_timesteps=actual_budget, timesteps=start_step,
                episodes=len(episode_rows), history=episode_rows[-100:],
                parameter_count=sum(p.numel() for p in model.policy.parameters()), **resumed)
        remaining = actual_budget - start_step
        if remaining > 0:
            model.learn(total_timesteps=settings.total_timesteps if not resume else remaining,
                        callback=Progress(), reset_num_timesteps=not resume)
        save_checkpoint(model, directory)
        publish(timesteps=model.num_timesteps, episodes=len(episode_rows), history=episode_rows[-100:],
                checkpoint=True, checkpoint_timesteps=model.num_timesteps,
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
                eval_seed = evaluation_seed(settings.seed, index)
                for label in EVALUATION_POLICIES:
                    obs, _ = evaluation_env.reset(seed=eval_seed)
                    rng = np.random.default_rng(eval_seed + 1)
                    # Sampled PPO actions draw from torch's generator; DQN's epsilon-greedy
                    # draws from NumPy's global generator and the action space. Reseed all per episode.
                    torch.manual_seed(eval_seed + 2)
                    np.random.seed(eval_seed + 2)
                    model.action_space.seed(eval_seed + 2)
                    reward_sum = 0.0
                    for step in range(1, env_config.max_steps + 1):
                        if label == "ppo":
                            action, _ = model.predict(obs, deterministic=True)
                        elif label == "ppo_stochastic":
                            action, _ = model.predict(obs, deterministic=False)
                        else:
                            action = rng.integers(3)
                        obs, reward, terminated, truncated, info = evaluation_env.step(int(action))
                        reward_sum += reward
                        if terminated or truncated:
                            break
                    results.append({"policy": label, "seed": eval_seed, "reward": reward_sum,
                                    "steps": step, "success": bool(info["target_reached"]),
                                    "poisoned": bool(info["poisoned"])})
                publish(evaluation_done=index + 1)
        finally:
            evaluation_env.close()
        summary = {}
        for label in EVALUATION_POLICIES:
            rows = [r for r in results if r["policy"] == label]
            successes = [r["steps"] for r in rows if r["success"]]
            summary[label] = {"episodes": len(rows), "success_rate": float(np.mean([r["success"] for r in rows])),
                              "mean_reward": float(np.mean([r["reward"] for r in rows])),
                              "poison_rate": float(np.mean([r["poisoned"] for r in rows])),
                              "timeout_rate": float(np.mean([not (r["success"] or r["poisoned"]) for r in rows])),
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
            "timesteps": 0, "planned_timesteps": effective_budget(settings),
            "episodes": 0, "elapsed_seconds": 0, "checkpoint": False, "history": [],
            "evaluation_done": 0, "evaluation_episodes": settings.evaluation_episodes}
