"""Hand-coded odor follower: the no-learning baseline a trained policy must beat."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from agents.base_agent import BaseAgent, Observation

FORWARD, TURN_LEFT, TURN_RIGHT = 0, 1, 2


class OdorFollowAgent(BaseAgent):
    """Steer toward the stronger antenna; turn when walking forward lost odor.

    Two classic insect reflexes, no parameters learned:

    * Tropotaxis (Braitenberg steering): if the relative left/right difference
      ``(L - R) / (L + R)`` exceeds ``deadband``, turn toward the stronger side,
      otherwise walk forward. The ratio is scale-free, so it works at any distance.
    * Klinokinesis: if the last step was forward and total odor fell, the fly is
      heading away from the source (where both antennas read almost the same),
      so turn toward the stronger side until the odor rises again.

    Reads only the odor observation, exactly like the trained agents.

    On the default arena the balance is about ``tanh(decay * offset * sin(bearing))``,
    so one 15-degree turn moves it by up to ~0.02. A smaller deadband makes the
    fly wobble left/right forever without walking; 0.02 is the step size itself.
    """

    def __init__(self, deadband: float = 0.02) -> None:
        if deadband < 0:
            raise ValueError("deadband cannot be negative.")
        self.deadband = deadband
        self.reset()

    def act(self, observation: Observation) -> int:
        # Receptor channels ([left..., right...]) are summed per side: the rule
        # cannot tell odors apart, so with a poison it heads for the stronger smell.
        half = len(observation) // 2
        left, right = float(np.sum(observation[:half])), float(np.sum(observation[half:]))
        total = left + right
        balance = (left - right) / total if total > 0 else 0.0
        toward_stronger = TURN_LEFT if balance >= 0 else TURN_RIGHT
        lost_odor = self._last_action == FORWARD and self._last_total is not None and total < self._last_total
        if lost_odor or abs(balance) > self.deadband:
            action = toward_stronger
        else:
            action = FORWARD
        self._last_action, self._last_total = action, total
        return action

    def observe(self, observation, action, reward, next_observation, done) -> None:
        pass

    def reset(self) -> None:
        self._last_action: int | None = None
        self._last_total: float | None = None

    def save(self, path: str | Path) -> None:
        raise NotImplementedError("OdorFollowAgent is hand-coded; it has no learned state to save.")

    def load(self, path: str | Path) -> None:
        raise NotImplementedError("OdorFollowAgent is hand-coded; it has no learned state to load.")
