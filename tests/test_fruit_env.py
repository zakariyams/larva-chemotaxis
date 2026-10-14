import math

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from config import FruitEnvConfig
from environment import FruitEnv
from environment.fruit_env import EnvironmentState


def test_gymnasium_contract_and_observation_space() -> None:
    env = FruitEnv(FruitEnvConfig(observation_mode="position"))
    check_env(env, skip_render_check=True)
    observation, info = env.reset(seed=10)

    assert env.observation_space.contains(observation)
    assert info == {"steps": 0, "target_reached": False, "poisoned": False}
    env.close()


@pytest.mark.parametrize("mode,shape", [("position", (5,)), ("odor", (2,))])
def test_observation_modes(mode: str, shape: tuple[int, ...]) -> None:
    env = FruitEnv(FruitEnvConfig(observation_mode=mode))
    observation, _ = env.reset(seed=2)

    assert observation.shape == shape
    assert observation.dtype == np.float32
    assert env.observation_space.contains(observation)


def test_disabled_odor_returns_only_zero_sensor_readings() -> None:
    env = FruitEnv(FruitEnvConfig(observation_mode="odor", odor_enabled=False))
    observation, _ = env.reset(seed=3)
    np.testing.assert_array_equal(observation, np.zeros(2, dtype=np.float32))


def test_reset_is_reproducible_including_odor_noise() -> None:
    env = FruitEnv(
        FruitEnvConfig(observation_mode="odor", odor_enabled=True, odor_noise_std=0.05)
    )
    first, _ = env.reset(seed=42)
    second, _ = env.reset(seed=42)
    np.testing.assert_array_equal(first, second)


def test_config_seed_starts_a_reproducible_nonrepeating_sequence() -> None:
    config = FruitEnvConfig(observation_mode="position", seed=17)
    first_env = FruitEnv(config)
    second_env = FruitEnv(config)

    first_sequence = [first_env.reset()[0], first_env.reset()[0]]
    second_sequence = [second_env.reset()[0], second_env.reset()[0]]

    np.testing.assert_array_equal(first_sequence[0], second_sequence[0])
    np.testing.assert_array_equal(first_sequence[1], second_sequence[1])
    assert not np.array_equal(first_sequence[0], first_sequence[1])


def test_turning_and_movement_are_correct() -> None:
    config = FruitEnvConfig(observation_mode="position", move_distance=1.0, turn_angle=math.pi / 2)
    env = FruitEnv(config)
    env.reset(seed=1)
    env._state = EnvironmentState(
        agent_position=np.array([5.0, 5.0]),
        fruit_position=np.array([9.0, 9.0]),
        heading=0.0,
    )

    observation, _, _, _, _ = env.step(1)
    assert observation[4] == pytest.approx(0.25)
    observation, _, _, _, _ = env.step(0)
    np.testing.assert_allclose(observation[:2], [0.5, 0.6], atol=1e-7)


def test_forward_motion_is_clamped_to_arena() -> None:
    env = FruitEnv(FruitEnvConfig(observation_mode="position", move_distance=2.0))
    env.reset(seed=1)
    env._state = EnvironmentState(
        agent_position=np.array([9.5, 5.0]),
        fruit_position=np.array([1.0, 1.0]),
        heading=0.0,
    )
    observation, _, _, _, _ = env.step(0)
    assert observation[0] == 1.0


def test_target_termination_and_reward() -> None:
    config = FruitEnvConfig(observation_mode="position", move_distance=0.25, fruit_radius=0.5)
    env = FruitEnv(config)
    env.reset(seed=1)
    env._state = EnvironmentState(
        agent_position=np.array([1.0, 1.0]),
        fruit_position=np.array([1.7, 1.0]),
        heading=0.0,
    )
    _, reward, terminated, truncated, info = env.step(0)

    assert reward == config.target_reward
    assert terminated is True
    assert truncated is False
    assert info["target_reached"] is True


def test_max_steps_truncates_episode() -> None:
    config = FruitEnvConfig(observation_mode="odor", odor_enabled=False, max_steps=1)
    env = FruitEnv(config)
    env.reset(seed=1)
    env._state = EnvironmentState(
        agent_position=np.array([1.0, 1.0]),
        fruit_position=np.array([8.0, 8.0]),
        heading=0.0,
    )
    _, reward, terminated, truncated, info = env.step(1)

    assert reward == config.step_penalty
    assert terminated is False
    assert truncated is True
    assert info["steps"] == 1


def test_rgb_array_rendering() -> None:
    pytest.importorskip("pygame")
    config = FruitEnvConfig(render_mode="rgb_array", render_size=128)
    env = FruitEnv(config)
    env.reset(seed=5)
    frame = env.render()

    assert frame is not None
    assert frame.shape == (128, 128, 3)
    assert frame.dtype == np.uint8
    env.close()
