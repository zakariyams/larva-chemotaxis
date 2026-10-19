"""The environment: Gymnasium contract, dynamics, rewards, odor readings and receptor profiles."""
import math

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from environment import FruitEnv, FruitEnvConfig, env_config_from_dict
from environment.fruit_env import FORWARD, TURN_LEFT, EnvironmentState
from environment.odor import OdorField
from environment.receptors import cosine, odor_profiles


def place(env, agent, fruit, heading=0.0, poison=None):
    """Put the fly and the sources at known positions."""
    env._state = EnvironmentState(np.array(agent, dtype=float), np.array(fruit, dtype=float), heading,
                                  poison_position=None if poison is None else np.array(poison, dtype=float))


def test_gymnasium_contract_and_observation():
    env = FruitEnv()
    check_env(env, skip_render_check=True)
    observation, info = env.reset(seed=10)
    assert observation.shape == (42,) and observation.dtype == np.float32
    assert env.observation_space.contains(observation)
    assert info == {"steps": 0, "target_reached": False, "poisoned": False}   # no privileged information


def test_seeded_resets_are_reproducible_and_continue_the_stream():
    config = FruitEnvConfig(seed=17, odor_noise_std=0.05)
    first, second = FruitEnv(config), FruitEnv(config)
    a = [first.reset()[0], first.reset()[0]]
    b = [second.reset()[0], second.reset()[0]]
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])
    assert not np.array_equal(a[0], a[1])   # the second episode is a new layout
    np.testing.assert_array_equal(first.reset(seed=42)[0], first.reset(seed=42)[0])


def test_sources_are_separated_and_the_fly_starts_outside_them():
    config = FruitEnvConfig()
    env = FruitEnv(config)
    for seed in range(50):
        env.reset(seed=seed)
        state = env.world_state()
        fruit, poison, fly = (np.array(state[k]) for k in ("fruit_position", "poison_position", "agent_position"))
        assert np.linalg.norm(fruit - poison) >= config.source_separation
        assert min(np.linalg.norm(fly - fruit), np.linalg.norm(fly - poison)) > config.fruit_radius


def test_turning_moving_and_wall_clipping():
    env = FruitEnv(FruitEnvConfig(move_distance=1.0, turn_angle=math.pi / 2))
    env.reset(seed=1)
    place(env, agent=[5.0, 5.0], fruit=[9.0, 1.0])
    env.step(TURN_LEFT)
    assert env.world_state()["heading"] == pytest.approx(math.pi / 2)
    env.step(FORWARD)
    np.testing.assert_allclose(env.world_state()["agent_position"], [5.0, 6.0], atol=1e-9)
    place(env, agent=[9.5, 5.0], fruit=[1.0, 1.0])
    env.step(FORWARD)
    assert env.world_state()["agent_position"][0] == 10.0


def test_rewards_and_episode_ends():
    config = FruitEnvConfig(max_steps=2)
    env = FruitEnv(config)
    env.reset(seed=1)
    place(env, agent=[1.0, 1.0], fruit=[1.7, 1.0], poison=[8.0, 8.0])
    _, reward, terminated, truncated, info = env.step(FORWARD)
    assert (reward, terminated, truncated, info["target_reached"]) == (config.target_reward, True, False, True)

    env.reset(seed=1)
    place(env, agent=[8.0, 8.0], fruit=[1.0, 1.0], poison=[8.0, 8.0])
    _, reward, terminated, truncated, info = env.step(TURN_LEFT)
    assert (reward, terminated, info["poisoned"], info["target_reached"]) == (config.poison_reward, True, True, False)

    env.reset(seed=1)
    place(env, agent=[1.0, 1.0], fruit=[8.0, 8.0], poison=[8.0, 1.0])
    assert env.step(TURN_LEFT)[1:4] == (config.step_penalty, False, False)
    assert env.step(TURN_LEFT)[1:4] == (config.step_penalty, False, True)   # truncated after max_steps


def test_channels_read_the_profile_weighted_concentrations():
    env = FruitEnv()
    observation, _ = env.reset(seed=3)
    state = env.world_state()
    field = OdorField(env.config.odor_decay, env.config.odor_sensor_offset)
    sensors = field.sensor_positions(np.array(state["agent_position"]), state["heading"])
    for side, sensor in enumerate(sensors):
        expected = (env.fruit_profile * field.concentration(sensor, np.array(state["fruit_position"]))
                    + env.poison_profile * field.concentration(sensor, np.array(state["poison_position"])))
        np.testing.assert_allclose(observation[21 * side:21 * (side + 1)], np.clip(expected, 0, 1), atol=1e-6)


def test_sensor_geometry_and_noise_are_seeded_and_bounded():
    field = OdorField(decay=1.0, sensor_offset=0.5, noise_std=0.1)
    left, right = field.sensor_positions(np.array([2.0, 2.0]), heading=0.0)
    np.testing.assert_allclose(left, [2.0, 2.5])
    np.testing.assert_allclose(right, [2.0, 1.5])
    assert field.concentration(np.array([2.0, 2.0]), np.array([2.0, 3.0])) == math.exp(-1.0)
    sources = [(np.array([3.0, 4.0]), np.ones(3))]
    first = field.read(np.array([1.0, 1.0]), 0.3, sources, np.random.default_rng(7))
    second = field.read(np.array([1.0, 1.0]), 0.3, sources, np.random.default_rng(7))
    np.testing.assert_array_equal(first, second)
    assert first.shape == (6,) and np.all((0.0 <= first) & (first <= 1.0))


@pytest.mark.parametrize("similarity", [0.0, 0.5, 0.8, 0.95, 1.0])
def test_profiles_reach_the_requested_similarity(similarity):
    fruit, poison = odor_profiles(21, similarity, seed=0)
    assert fruit.max() == pytest.approx(1.0) and poison.max() == pytest.approx(1.0)
    assert (fruit >= 0).all() and (poison >= 0).all()
    unrelated = cosine(*odor_profiles(21, 0.0, seed=0))
    assert cosine(fruit, poison) == pytest.approx(max(similarity, unrelated), abs=1e-6)


def test_config_rejects_a_poison_cheaper_than_timing_out():
    with pytest.raises(ValueError, match="timeout"):
        FruitEnvConfig(poison_reward=-1.0)   # timing out costs 200 * -0.01 = -2


def test_saved_arenas_load_without_removed_fields():
    saved = {"arena_width": 10.0, "render_mode": None, "render_fps": 30, "observation_mode": "odor",
             "odor_enabled": True, "seed": 3}
    assert env_config_from_dict(saved) == FruitEnvConfig(seed=3)
    with pytest.raises(ValueError, match="observation_mode"):
        env_config_from_dict({**saved, "observation_mode": "position"})
