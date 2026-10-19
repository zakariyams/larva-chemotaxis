"""The random agent: the lower-bound baseline (report Table 2)."""
from __future__ import annotations

import numpy as np

from agents.base_agent import BaseAgent, Observation


class RandomAgent(BaseAgent):
    """Uniformly random actions, ignoring the observation."""

    def __init__(self) -> None:
        self._rng = np.random.default_rng()

    def reset(self, seed: int) -> None:
        # Offset from the episode seed so the agent's draws are independent of the arena's.
        self._rng = np.random.default_rng(seed + 1)

    def act(self, observation: Observation) -> int:
        return int(self._rng.integers(3))
