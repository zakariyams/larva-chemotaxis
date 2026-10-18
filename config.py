"""Configuration for the fruit-navigation environment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


ObservationMode = Literal["position", "odor"]


@dataclass(frozen=True, slots=True)
class FruitEnvConfig:
    """All tunable parameters used by :class:`environment.FruitEnv`.

    Angles are expressed in radians and arena distances use arbitrary units.
    Keeping this object immutable prevents an environment's spaces from becoming
    inconsistent with configuration changes made after construction.
    """

    arena_width: float = 10.0
    arena_height: float = 10.0
    max_steps: int = 200
    move_distance: float = 0.25
    turn_angle: float = 0.2617993877991494  # 15 degrees
    fruit_radius: float = 0.5
    observation_mode: ObservationMode = "odor"
    odor_enabled: bool = True
    odor_decay: float = 0.5
    odor_noise_std: float = 0.0
    odor_sensor_offset: float = 0.15
    target_reward: float = 1.0
    step_penalty: float = -0.01
    # Odor identity (environment/receptors.py). 0 keeps the original two-value
    # observation [left, right]; N > 0 observes N receptor channels per side,
    # ordered [left channels..., right channels...].
    receptor_channels: int = 0
    # A second, poisonous source: a terminal state with ``poison_reward``. Needs
    # receptor channels, otherwise fruit and poison smell identical.
    poison_enabled: bool = False
    poison_reward: float = -5.0
    odor_similarity: float = 0.0
    odor_profile_seed: int = 0
    # Minimum centre-to-centre distance between fruit and poison at reset.
    source_separation: float = 3.0
    seed: int | None = None

    def __post_init__(self) -> None:
        if self.arena_width <= 0 or self.arena_height <= 0:
            raise ValueError("Arena dimensions must be positive.")
        if self.max_steps <= 0:
            raise ValueError("max_steps must be positive.")
        if self.move_distance <= 0:
            raise ValueError("move_distance must be positive.")
        if not 0 < self.turn_angle <= 6.283185307179586:
            raise ValueError("turn_angle must be in (0, 2*pi].")
        if self.fruit_radius <= 0:
            raise ValueError("fruit_radius must be positive.")
        if 2 * self.fruit_radius >= min(self.arena_width, self.arena_height):
            raise ValueError("fruit_radius must be less than half each arena dimension.")
        if self.observation_mode not in ("position", "odor"):
            raise ValueError("observation_mode must be 'position' or 'odor'.")
        if self.odor_decay < 0:
            raise ValueError("odor_decay cannot be negative.")
        if self.odor_noise_std < 0:
            raise ValueError("odor_noise_std cannot be negative.")
        if self.odor_sensor_offset < 0:
            raise ValueError("odor_sensor_offset cannot be negative.")
        if self.receptor_channels < 0:
            raise ValueError("receptor_channels cannot be negative.")
        if self.poison_enabled:
            if self.receptor_channels == 0:
                raise ValueError("A poison source needs receptor_channels > 0; otherwise it is indistinguishable.")
            # Eating poison must be worse than wandering until timeout, or it becomes an exit.
            if self.poison_reward >= self.max_steps * self.step_penalty:
                raise ValueError("poison_reward must be below max_steps * step_penalty (the timeout return).")
            if self.source_separation < 2 * self.fruit_radius:
                raise ValueError("source_separation must keep the sources from overlapping.")
            if self.source_separation >= min(self.arena_width, self.arena_height) - 2 * self.fruit_radius:
                raise ValueError("source_separation is too large for this arena.")
        if not 0.0 <= self.odor_similarity <= 1.0:
            raise ValueError("odor_similarity must be in [0, 1].")


# Rendering settings that runs made before the renderer was removed still store in config.json.
REMOVED_FIELDS = ("render_mode", "render_size", "render_fps")


def env_config_from_dict(values: dict) -> FruitEnvConfig:
    """The arena of a saved run (its config.json ``environment``), ignoring removed fields."""
    return FruitEnvConfig(**{key: value for key, value in values.items() if key not in REMOVED_FIELDS})
