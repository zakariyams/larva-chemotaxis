"""DQN: the algorithm-level baseline (agent ``dqn_mlp``).

PPO trains every architecture, so architecture differences are not confounded by
the algorithm. DQN is the value-based, off-policy comparison (replay buffer,
target network, epsilon-greedy exploration) on the MLP only. Everything else is
shared with PPO through ``rl.ppo_training``: environment, observation, log-odor
sensory stage, rewards, budget, seed protocol and held-out evaluation.

DQN hyperparameters live in ``TrainingConfig`` as ``dqn_*`` fields so every run
manifest stays one flat, immutable record; this module owns their meaning.
"""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from rl.experiment_store import replace_file
from rl.sensory import arena_floor, features_extractor_kwargs

if TYPE_CHECKING:
    from rl.ppo_training import TrainingConfig

DQN_AGENTS = {"dqn_mlp"}
ARCHITECTURE = "64x64 Tanh Q-network with target network and replay buffer"
REPLAY_BUFFER = "replay_buffer.pkl"


def validate(config: TrainingConfig) -> None:
    """Checks for the ``dqn_*`` fields; called by ``TrainingConfig.__post_init__``."""
    if config.dqn_buffer_size < config.batch_size or config.dqn_train_freq < 1 or config.dqn_target_update_interval < 1:
        raise ValueError("DQN buffer must hold a batch; train frequency and target interval must be >= 1.")
    if not 0 < config.dqn_exploration_fraction <= 1 or not 0 <= config.dqn_exploration_final_eps <= 1:
        raise ValueError("DQN exploration fraction must be in (0, 1] and final epsilon in [0, 1].")


def build_dqn(env, config: TrainingConfig, *, policy_kwargs=None):
    """DQN with the PPO actor's shape (64x64 Tanh, 3 outputs) and the same sensory stage."""
    import torch
    from stable_baselines3 import DQN
    kwargs = dict(policy_kwargs) if policy_kwargs is not None else {"net_arch": [64, 64],
                                                                    "activation_fn": torch.nn.Tanh}
    if "features_extractor_class" not in kwargs:
        kwargs.update(features_extractor_kwargs(config.sensory_transform, arena_floor(env)))
    return DQN("MlpPolicy", env, device="cpu", verbose=0, policy_kwargs=kwargs, seed=config.seed,
               learning_rate=config.dqn_learning_rate, buffer_size=config.dqn_buffer_size,
               learning_starts=config.dqn_learning_starts, batch_size=config.batch_size, gamma=config.gamma,
               train_freq=config.dqn_train_freq, target_update_interval=config.dqn_target_update_interval,
               exploration_fraction=config.dqn_exploration_fraction,
               exploration_final_eps=config.dqn_exploration_final_eps)


def save_replay_buffer(model, directory: Path) -> None:
    """Write the replay buffer atomically next to model.zip, so a resumed run keeps its experience."""
    partial = directory / "replay_buffer.partial.pkl"
    model.save_replay_buffer(str(partial))
    replace_file(partial, directory / REPLAY_BUFFER)


def load_replay_buffer(model, directory: Path) -> None:
    if (directory / REPLAY_BUFFER).is_file():
        model.load_replay_buffer(str(directory / REPLAY_BUFFER))
