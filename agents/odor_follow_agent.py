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
        left, right = self.side_signals(observation)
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

    def side_signals(self, observation: Observation) -> tuple[float, float]:
        """One odor value per side. Receptor channels ([left..., right...]) are summed:
        this rule cannot tell odors apart, so with a poison it heads for the stronger smell."""
        half = len(observation) // 2
        return float(np.sum(observation[:half])), float(np.sum(observation[half:]))

    def observe(self, observation, action, reward, next_observation, done) -> None:
        pass

    def reset(self) -> None:
        self._last_action: int | None = None
        self._last_total: float | None = None

    def save(self, path: str | Path) -> None:
        raise NotImplementedError("OdorFollowAgent is hand-coded; it has no learned state to save.")

    def load(self, path: str | Path) -> None:
        raise NotImplementedError("OdorFollowAgent is hand-coded; it has no learned state to load.")


class InformedFollowAgent(OdorFollowAgent):
    """The same rule, told what the learner must discover: which odor is the fruit.

    Given the fruit and poison receptor profiles, each side's channels are a linear
    mix ``c_fruit * fruit + c_poison * poison`` (environment/odor.py, before
    saturation), so a least-squares fit recovers the fruit's concentration and the
    rule follows that alone. Any two distinct profiles separate exactly, so this
    reaches the privileged oracle at every odor similarity. It is the reference for
    "a designer who knows the answer"; a trained agent only gets the reward.
    """

    def __init__(self, fruit_profile, other_profiles=(), deadband: float = 0.02) -> None:
        basis = [np.asarray(fruit_profile, dtype=np.float64)] + [np.asarray(p, dtype=np.float64)
                                                                  for p in other_profiles]
        self._unmix = np.linalg.pinv(np.stack(basis, axis=1))[0]   # row giving the fruit coefficient
        super().__init__(deadband)

    def side_signals(self, observation: Observation) -> tuple[float, float]:
        half = len(observation) // 2
        if half != len(self._unmix):
            raise ValueError(f"Profiles have {len(self._unmix)} channels; observation has {half} per side.")
        sides = np.asarray(observation, dtype=np.float64).reshape(2, half)
        left, right = np.maximum(sides @ self._unmix, 0.0)
        return float(left), float(right)

    @classmethod
    def for_env(cls, env, deadband: float = 0.02) -> "InformedFollowAgent":
        """Built from a FruitEnv with receptor channels (its fixed fruit/poison profiles)."""
        env = getattr(env, "unwrapped", env)
        if env.fruit_profile is None:
            raise ValueError("The informed rule needs receptor channels.")
        others = [env.poison_profile] if env.config.poison_enabled else []
        return cls(env.fruit_profile, others, deadband)
