"""A trained PPO or DQN model used as an agent (inference only; training is in rl/training.py)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from agents.base_agent import BaseAgent, Observation


class TrainedAgent(BaseAgent):
    """Actions from a Stable-Baselines3 model.

    ``deterministic=False`` samples from the policy (DQN: epsilon-greedy with the
    final exploration rate); ``True`` takes the most likely action (greedy).
    """

    def __init__(self, model, deterministic: bool) -> None:
        self.model = model
        self.deterministic = deterministic

    @classmethod
    def load(cls, path: str | Path, agent: str, deterministic: bool) -> "TrainedAgent":
        """From a run's model.zip; ``agent`` (from its config.json) selects PPO or DQN."""
        from rl.models import load_model
        return cls(load_model(path, agent), deterministic)

    def reset(self, seed: int) -> None:
        # Sampled PPO actions draw from torch's global generator; DQN's epsilon-greedy
        # draws from NumPy's global generator and the action space. Seed all three.
        import torch
        torch.manual_seed(seed + 2)
        np.random.seed(seed + 2)
        self.model.action_space.seed(seed + 2)

    def act(self, observation: Observation) -> int:
        action, _ = self.model.predict(observation, deterministic=self.deterministic)
        return int(action)
