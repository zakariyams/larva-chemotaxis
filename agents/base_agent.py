"""Interface shared by all current and future agents."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray


Observation = NDArray[np.float32]


class BaseAgent(ABC):
    """Minimal interface between an agent and an episode runner."""

    @abstractmethod
    def act(self, observation: Observation) -> int:
        """Choose an action without assuming that learning happens here."""

    @abstractmethod
    def observe(
        self,
        observation: Observation,
        action: int,
        reward: float,
        next_observation: Observation,
        done: bool,
    ) -> None:
        """Receive one completed transition."""

    @abstractmethod
    def reset(self) -> None:
        """Reset episode-local agent state."""

    @abstractmethod
    def save(self, path: str | Path) -> None:
        """Persist agent state."""

    @abstractmethod
    def load(self, path: str | Path) -> None:
        """Restore agent state."""

