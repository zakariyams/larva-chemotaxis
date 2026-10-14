"""The Gymnasium-compatible fruit-navigation environment."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from numpy.typing import NDArray

from config import FruitEnvConfig
from environment.odor import OdorField
from environment.receptors import odor_profiles
from environment.renderer import FruitRenderer


@dataclass(slots=True)
class EnvironmentState:
    """Internal world state; this is deliberately not the agent observation."""

    agent_position: NDArray[np.float64]
    fruit_position: NDArray[np.float64]
    heading: float
    steps: int = 0
    poison_position: NDArray[np.float64] | None = None


class FruitEnv(gym.Env[NDArray[np.float32], int]):
    """A bounded 2D navigation task with position or bilateral-odor observations."""

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(self, config: FruitEnvConfig | None = None) -> None:
        super().__init__()
        self.config = config or FruitEnvConfig()
        self.render_mode = self.config.render_mode
        self.metadata = {**self.metadata, "render_fps": self.config.render_fps}
        self.action_space = spaces.Discrete(3)
        if self.config.observation_mode == "position":
            self.observation_space = spaces.Box(0.0, 1.0, shape=(5,), dtype=np.float32)
        else:
            width = 2 * self.config.receptor_channels if self.config.receptor_channels else 2
            self.observation_space = spaces.Box(0.0, 1.0, shape=(width,), dtype=np.float32)

        self._odor_field = OdorField(
            decay=self.config.odor_decay,
            sensor_offset=self.config.odor_sensor_offset,
            noise_std=self.config.odor_noise_std,
        )
        self.fruit_profile: NDArray[np.float64] | None = None
        self.poison_profile: NDArray[np.float64] | None = None
        if self.config.receptor_channels:
            self.fruit_profile, self.poison_profile = odor_profiles(
                self.config.receptor_channels, self.config.odor_similarity, self.config.odor_profile_seed
            )
        self._state: EnvironmentState | None = None
        self._renderer: FruitRenderer | None = None
        self._has_reset = False

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[NDArray[np.float32], dict[str, Any]]:
        """Start a new episode with seeded random positions and heading."""
        del options  # Reserved for future Gymnasium-compatible reset options.
        # A configured seed initializes the environment once. Subsequent
        # unseeded resets continue the RNG stream instead of replaying episode 1.
        effective_seed = seed
        if effective_seed is None and not self._has_reset:
            effective_seed = self.config.seed
        super().reset(seed=effective_seed)

        fruit_position = np.array(
            [
                self.np_random.uniform(self.config.fruit_radius, self.config.arena_width - self.config.fruit_radius),
                self.np_random.uniform(self.config.fruit_radius, self.config.arena_height - self.config.fruit_radius),
            ],
            dtype=np.float64,
        )
        # Without poison the draw order is unchanged, so legacy seeds give the same episodes.
        poison_position = self._sample_poison_position(fruit_position) if self.config.poison_enabled else None
        agent_position = self._sample_agent_position(fruit_position, poison_position)
        heading = float(self.np_random.uniform(0.0, 2.0 * math.pi))
        self._state = EnvironmentState(agent_position, fruit_position, heading, poison_position=poison_position)
        self._has_reset = True

        observation = self._get_observation()
        info = self._get_info(target_reached=False)
        if self.render_mode == "human":
            self.render()
        return observation, info

    def step(
        self, action: int
    ) -> tuple[NDArray[np.float32], float, bool, bool, dict[str, Any]]:
        """Apply a forward, left-turn, or right-turn action."""
        if self._state is None:
            raise RuntimeError("Call reset() before step().")
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action {action!r}; expected 0, 1, or 2.")

        if action == 0:
            displacement = self.config.move_distance * np.array(
                [math.cos(self._state.heading), math.sin(self._state.heading)], dtype=np.float64
            )
            self._state.agent_position = np.clip(
                self._state.agent_position + displacement,
                np.array([0.0, 0.0]),
                np.array([self.config.arena_width, self.config.arena_height]),
            )
        elif action == 1:
            self._state.heading = (self._state.heading + self.config.turn_angle) % (2.0 * math.pi)
        else:
            self._state.heading = (self._state.heading - self.config.turn_angle) % (2.0 * math.pi)

        self._state.steps += 1
        reached = self._distance_to_target() <= self.config.fruit_radius
        poisoned = self._distance_to_poison() <= self.config.fruit_radius
        terminated = reached or poisoned
        truncated = self._state.steps >= self.config.max_steps and not terminated
        if reached:
            reward = self.config.target_reward
        elif poisoned:
            reward = self.config.poison_reward
        else:
            reward = self.config.step_penalty
        observation = self._get_observation()
        info = self._get_info(target_reached=reached, poisoned=poisoned)
        if self.render_mode == "human":
            self.render()
        return observation, float(reward), terminated, truncated, info

    def render(self) -> NDArray[np.uint8] | None:
        """Render the current state according to ``config.render_mode``."""
        if self.render_mode is None:
            return None
        if self._state is None:
            raise RuntimeError("Call reset() before render().")
        if self._renderer is None:
            self._renderer = FruitRenderer(
                self.config.arena_width,
                self.config.arena_height,
                self.config.render_size,
                self.config.render_fps,
            )
        return self._renderer.render(
            self._state.agent_position,
            self._state.heading,
            self._state.fruit_position,
            self.config.fruit_radius,
            self.render_mode,
            steps=self._state.steps,
            max_steps=self.config.max_steps,
            odor_field=self._odor_field if self.config.odor_enabled else None,
            poison_position=self._state.poison_position,
        )

    def close(self) -> None:
        """Release resources held by the renderer."""
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def debug_state(self) -> dict[str, Any]:
        """Return human-facing state for renderers and experiment dashboards.

        This method intentionally exposes privileged world information and must
        never be used as an agent observation. It performs no random sampling,
        so inspecting the state cannot change a seeded trajectory.
        """
        if self._state is None:
            raise RuntimeError("Call reset() before requesting debug state.")
        sensors: dict[str, Any] | None = None
        if self.config.odor_enabled:
            left_position, right_position = self._odor_field.sensor_positions(
                self._state.agent_position, self._state.heading
            )
            sensors = {
                "left": self._odor_field.concentration(left_position, self._state.fruit_position),
                "right": self._odor_field.concentration(right_position, self._state.fruit_position),
                "left_position": left_position.tolist(),
                "right_position": right_position.tolist(),
            }
            if self.config.receptor_channels:
                # Noise-free channel readings, so inspection never draws from the episode RNG.
                sensors["channels"] = {
                    side: np.clip(sum(profile * self._odor_field.concentration(sensor, source)
                                      for source, profile in self._odor_sources()), 0.0, 1.0).tolist()
                    for side, sensor in (("left", left_position), ("right", right_position))
                }
        poison = self._state.poison_position
        return {
            "poison_position": poison.tolist() if poison is not None else None,
            "distance_to_poison": self._distance_to_poison() if poison is not None else None,
            "agent_position": self._state.agent_position.tolist(),
            "fruit_position": self._state.fruit_position.tolist(),
            "heading": self._state.heading,
            "steps": self._state.steps,
            "distance_to_target": self._distance_to_target(),
            "sensors": sensors,
        }

    def _sample_poison_position(self, fruit_position: NDArray[np.float64]) -> NDArray[np.float64]:
        radius = self.config.fruit_radius
        for _ in range(1_000):
            candidate = np.array(
                [
                    self.np_random.uniform(radius, self.config.arena_width - radius),
                    self.np_random.uniform(radius, self.config.arena_height - radius),
                ],
                dtype=np.float64,
            )
            if np.linalg.norm(candidate - fruit_position) >= self.config.source_separation:
                return candidate
        raise RuntimeError("Could not place the poison at the required separation.")

    def _sample_agent_position(
        self, fruit_position: NDArray[np.float64], poison_position: NDArray[np.float64] | None = None
    ) -> NDArray[np.float64]:
        for _ in range(1_000):
            candidate = self.np_random.uniform(
                low=np.array([0.0, 0.0]),
                high=np.array([self.config.arena_width, self.config.arena_height]),
            ).astype(np.float64)
            clear_of_poison = poison_position is None or np.linalg.norm(candidate - poison_position) > self.config.fruit_radius
            if np.linalg.norm(candidate - fruit_position) > self.config.fruit_radius and clear_of_poison:
                return candidate
        raise RuntimeError("Could not sample a non-overlapping agent position.")

    def _distance_to_target(self) -> float:
        assert self._state is not None
        return float(np.linalg.norm(self._state.agent_position - self._state.fruit_position))

    def _distance_to_poison(self) -> float:
        assert self._state is not None
        if self._state.poison_position is None:
            return math.inf
        return float(np.linalg.norm(self._state.agent_position - self._state.poison_position))

    def _odor_sources(self) -> list[tuple[NDArray[np.float64], NDArray[np.float64]]]:
        assert self._state is not None and self.fruit_profile is not None and self.poison_profile is not None
        sources = [(self._state.fruit_position, self.fruit_profile)]
        if self._state.poison_position is not None:
            sources.append((self._state.poison_position, self.poison_profile))
        return sources

    def _get_observation(self) -> NDArray[np.float32]:
        assert self._state is not None
        if self.config.observation_mode == "position":
            return np.array(
                [
                    self._state.agent_position[0] / self.config.arena_width,
                    self._state.agent_position[1] / self.config.arena_height,
                    self._state.fruit_position[0] / self.config.arena_width,
                    self._state.fruit_position[1] / self.config.arena_height,
                    self._state.heading / (2.0 * math.pi),
                ],
                dtype=np.float32,
            )
        if not self.config.odor_enabled:
            return np.zeros(self.observation_space.shape, dtype=np.float32)
        if self.config.receptor_channels:
            return self._odor_field.read_channels(
                self._state.agent_position, self._state.heading, self._odor_sources(), self.np_random
            )
        return self._odor_field.read(
            self._state.agent_position,
            self._state.heading,
            self._state.fruit_position,
            self.np_random,
        )

    def _get_info(self, *, target_reached: bool, poisoned: bool = False) -> dict[str, Any]:
        assert self._state is not None
        # Coordinates and distance stay out of info so odor-mode agents cannot
        # accidentally consume privileged navigation information.
        return {"steps": self._state.steps, "target_reached": target_reached, "poisoned": poisoned}
