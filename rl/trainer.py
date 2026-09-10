"""Reusable environment-agent interaction loop."""

from __future__ import annotations

from dataclasses import dataclass

from agents.base_agent import BaseAgent
from environment.fruit_env import FruitEnv


@dataclass(frozen=True, slots=True)
class EpisodeResult:
    """Summary statistics for one completed episode."""

    total_reward: float
    steps: int
    target_reached: bool
    terminated: bool
    truncated: bool


class EpisodeRunner:
    """Connect an interchangeable agent to the environment."""

    def __init__(self, env: FruitEnv, agent: BaseAgent) -> None:
        self.env = env
        self.agent = agent

    def run_episode(self, *, seed: int | None = None) -> EpisodeResult:
        observation, _ = self.env.reset(seed=seed)
        self.agent.reset()
        total_reward = 0.0

        while True:
            action = self.agent.act(observation)
            next_observation, reward, terminated, truncated, info = self.env.step(action)
            done = terminated or truncated
            self.agent.observe(observation, action, reward, next_observation, done)
            total_reward += reward
            observation = next_observation
            if done:
                return EpisodeResult(
                    total_reward=total_reward,
                    steps=int(info["steps"]),
                    target_reached=bool(info["target_reached"]),
                    terminated=terminated,
                    truncated=truncated,
                )

