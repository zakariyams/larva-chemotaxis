"""A small, configurable odor model independent of environment dynamics."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray


class OdorField:
    """Distance-decaying odor field sampled by two lateral sensors."""

    def __init__(self, decay: float, sensor_offset: float, noise_std: float = 0.0) -> None:
        if decay < 0 or sensor_offset < 0 or noise_std < 0:
            raise ValueError("Odor parameters cannot be negative.")
        self.decay = decay
        self.sensor_offset = sensor_offset
        self.noise_std = noise_std

    def concentration(self, position: NDArray[np.float64], source: NDArray[np.float64]) -> float:
        """Return ``exp(-decay * distance)`` at a world-space position."""
        distance = float(np.linalg.norm(position - source))
        return math.exp(-self.decay * distance)

    def sensor_positions(
        self, agent_position: NDArray[np.float64], heading: float
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the left and right sensor positions for an agent pose."""
        left_direction = np.array([-math.sin(heading), math.cos(heading)], dtype=np.float64)
        left = agent_position + self.sensor_offset * left_direction
        right = agent_position - self.sensor_offset * left_direction
        return left, right

    def read(
        self,
        agent_position: NDArray[np.float64],
        heading: float,
        source: NDArray[np.float64],
        rng: np.random.Generator,
    ) -> NDArray[np.float32]:
        """Read both sensors, applying optional independent Gaussian noise."""
        left_position, right_position = self.sensor_positions(agent_position, heading)
        readings = np.array(
            [
                self.concentration(left_position, source),
                self.concentration(right_position, source),
            ],
            dtype=np.float64,
        )
        if self.noise_std:
            readings += rng.normal(0.0, self.noise_std, size=2)
        return np.clip(readings, 0.0, 1.0).astype(np.float32)

    def read_channels(
        self,
        agent_position: NDArray[np.float64],
        heading: float,
        sources: list[tuple[NDArray[np.float64], NDArray[np.float64]]],
        rng: np.random.Generator,
    ) -> NDArray[np.float32]:
        """Receptor-channel readings ``[left channels..., right channels...]``.

        ``sources`` are (position, receptor profile) pairs. Each channel sums
        ``profile[r] * concentration`` over sources, adds independent noise and
        saturates at 1, like a receptor at its maximum firing rate.
        """
        left_position, right_position = self.sensor_positions(agent_position, heading)
        sides = [sum(profile * self.concentration(sensor, position) for position, profile in sources)
                 for sensor in (left_position, right_position)]
        readings = np.concatenate(sides).astype(np.float64)
        if self.noise_std:
            readings += rng.normal(0.0, self.noise_std, size=readings.shape)
        return np.clip(readings, 0.0, 1.0).astype(np.float32)

