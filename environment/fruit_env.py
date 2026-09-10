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
from environment.renderer import FruitRenderer


@dataclass(slots=True)
class EnvironmentState:
    """Internal world state; this is deliberately not the agent observation."""

    agent_position: NDArray[np.float64]
    fruit_position: NDArray[np.float64]
    heading: float
    steps: int = 0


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
            self.observation_space = spaces.Box(0.0, 1.0, shape=(2,), dtype=np.float32)

        self._odor_field = OdorField(
            decay=self.config.odor_decay,
            sensor_offset=self.config.odor_sensor_offset,
            noise_std=self.config.odor_noise_std,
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
        agent_position = self._sample_agent_position(fruit_position)
        heading = float(self.np_random.uniform(0.0, 2.0 * math.pi))
        self._state = EnvironmentState(agent_position, fruit_position, heading)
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
        terminated = self._distance_to_target() <= self.config.fruit_radius
        truncated = self._state.steps >= self.config.max_steps and not terminated
        reward = self.config.target_reward if terminated else self.config.step_penalty
        observation = self._get_observation()
        info = self._get_info(target_reached=terminated)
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
        return {
            "agent_position": self._state.agent_position.tolist(),
            "fruit_position": self._state.fruit_position.tolist(),
            "heading": self._state.heading,
            "steps": self._state.steps,
            "distance_to_target": self._distance_to_target(),
            "sensors": sensors,
        }

    def _sample_agent_position(self, fruit_position: NDArray[np.float64]) -> NDArray[np.float64]:
        for _ in range(1_000):
            candidate = self.np_random.uniform(
                low=np.array([0.0, 0.0]),
                high=np.array([self.config.arena_width, self.config.arena_height]),
            ).astype(np.float64)
            if np.linalg.norm(candidate - fruit_position) > self.config.fruit_radius:
                return candidate
        raise RuntimeError("Could not sample a non-overlapping agent position.")

    def _distance_to_target(self) -> float:
        assert self._state is not None
        return float(np.linalg.norm(self._state.agent_position - self._state.fruit_position))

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
            return np.zeros(2, dtype=np.float32)
        return self._odor_field.read(
            self._state.agent_position,
            self._state.heading,
            self._state.fruit_position,
            self.np_random,
        )

    def _get_info(self, *, target_reached: bool) -> dict[str, Any]:
        assert self._state is not None
        # Coordinates and distance stay out of info so odor-mode agents cannot
        # accidentally consume privileged navigation information.
        return {"steps": self._state.steps, "target_reached": target_reached}
