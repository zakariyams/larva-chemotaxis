"""Inference adapter; PPO updates belong to the training worker, not observe()."""
from pathlib import Path
from typing import Any

from agents.base_agent import BaseAgent, Observation


class PPOAgent(BaseAgent):
    def __init__(self, model: Any = None, deterministic: bool = True) -> None:
        self.model = model
        # True: most-likely action. False: sample from the policy distribution,
        # which escapes loops a memoryless argmax policy cannot (e.g. facing a wall).
        self.deterministic = deterministic

    def act(self, observation: Observation) -> int:
        if self.model is None:
            raise RuntimeError("Load a PPO checkpoint before acting.")
        action, _ = self.model.predict(observation, deterministic=self.deterministic)
        return int(action)

    def observe(self, observation, action, reward, next_observation, done) -> None:
        pass

    def reset(self) -> None:
        pass  # The initial MLP policy has no recurrent state.

    def save(self, path: str | Path) -> None:
        self.model.save(str(path))

    def load(self, path: str | Path) -> None:
        from stable_baselines3 import PPO
        self.model = PPO.load(str(path), device="cpu")
