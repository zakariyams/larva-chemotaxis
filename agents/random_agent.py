"""Non-learning agent used to validate environment integration."""

from __future__ import annotations

from pathlib import Path

from gymnasium import spaces

from agents.base_agent import BaseAgent, Observation


class RandomAgent(BaseAgent):
    """Sample valid actions from a Gymnasium action space."""

    def __init__(self, action_space: spaces.Space[int], seed: int | None = None) -> None:
        self.action_space = action_space
        self.action_space.seed(seed)

    def act(self, observation: Observation) -> int:
        del observation
        return int(self.action_space.sample())

    def observe(
        self,
        observation: Observation,
        action: int,
        reward: float,
        next_observation: Observation,
        done: bool,
    ) -> None:
        del observation, action, reward, next_observation, done

    def reset(self) -> None:
        pass

    def save(self, path: str | Path) -> None:
        raise NotImplementedError("RandomAgent has no learned state to save.")

    def load(self, path: str | Path) -> None:
        raise NotImplementedError("RandomAgent has no learned state to load.")

