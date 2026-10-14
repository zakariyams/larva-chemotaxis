import pytest

from agents.odor_follow_agent import FORWARD, TURN_LEFT, TURN_RIGHT, OdorFollowAgent
from config import FruitEnvConfig
from environment import FruitEnv
from rl.ppo_training import evaluation_seed


def test_steers_toward_stronger_antenna() -> None:
    agent = OdorFollowAgent()
    assert agent.act([0.6, 0.4]) == TURN_LEFT
    agent.reset()
    assert agent.act([0.4, 0.6]) == TURN_RIGHT
    agent.reset()
    assert agent.act([0.5, 0.5]) == FORWARD


def test_turns_when_walking_forward_lost_odor() -> None:
    agent = OdorFollowAgent()
    assert agent.act([0.5, 0.5]) == FORWARD
    assert agent.act([0.401, 0.4]) == TURN_LEFT  # balanced, but weaker than before


def test_rejects_negative_deadband() -> None:
    with pytest.raises(ValueError):
        OdorFollowAgent(deadband=-0.1)


def test_solves_default_noise_free_arena() -> None:
    env, agent = FruitEnv(FruitEnvConfig()), OdorFollowAgent()
    successes = 0
    for index in range(20):
        obs, _ = env.reset(seed=evaluation_seed(0, index))
        agent.reset()
        for _ in range(env.config.max_steps):
            obs, _, terminated, truncated, _ = env.step(agent.act(obs))
            if terminated or truncated:
                break
        successes += terminated
    env.close()
    assert successes == 20
