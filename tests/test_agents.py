"""The baseline agents and the shared held-out evaluation."""
from dataclasses import asdict

import numpy as np
import pytest

from agents import InformedFollowAgent, OdorFollowAgent, RandomAgent
from environment import FruitEnv, FruitEnvConfig
from environment.fruit_env import FORWARD, TURN_LEFT, TURN_RIGHT
from rl.evaluation import INFORMED_RULE, ODOR_RULE, evaluate, evaluate_rules, evaluation_seed, summarize


def sides(left: float, right: float) -> np.ndarray:
    """An observation whose channels sum to ``left`` and ``right``."""
    return np.array([left] + [0.0] * 20 + [right] + [0.0] * 20, dtype=np.float32)


def test_odor_rule_steers_toward_the_stronger_side():
    agent = OdorFollowAgent()
    assert agent.act(sides(0.6, 0.4)) == TURN_LEFT
    agent.reset(0)
    assert agent.act(sides(0.4, 0.6)) == TURN_RIGHT
    agent.reset(0)
    assert agent.act(sides(0.5, 0.5)) == FORWARD


def test_odor_rule_turns_when_walking_forward_lost_odor():
    agent = OdorFollowAgent()
    assert agent.act(sides(0.5, 0.5)) == FORWARD
    assert agent.act(sides(0.401, 0.4)) == TURN_LEFT   # balanced, but weaker than before
    with pytest.raises(ValueError):
        OdorFollowAgent(deadband=-0.1)


def test_odor_rule_always_finds_a_lone_fruit():
    rows = evaluate(FruitEnvConfig(poison_enabled=False), {"rule": OdorFollowAgent()}, training_seed=0, episodes=20)
    assert all(row["success"] for row in rows)


def test_informed_rule_avoids_the_poison_the_odor_rule_eats():
    results = evaluate_rules(asdict(FruitEnvConfig(odor_similarity=0.95)), training_seed=3, episodes=30)
    odor, informed = results[ODOR_RULE], results[INFORMED_RULE]
    assert odor["poison_rate"] > 0
    assert informed["success_rate"] > odor["success_rate"] and informed["poison_rate"] < odor["poison_rate"]
    assert odor["success_rate"] + odor["poison_rate"] + odor["timeout_rate"] == pytest.approx(1.0)


def test_informed_rule_follows_only_the_fruit():
    env = FruitEnv()
    agent = InformedFollowAgent.for_env(env)
    fruit_left = np.concatenate([env.fruit_profile * 0.3, env.fruit_profile * 0.1])
    poison_right = np.concatenate([env.poison_profile * 0.1, env.poison_profile * 0.9])
    assert agent.act((fruit_left + poison_right).astype(np.float32)) == TURN_LEFT   # despite more smell on the right


def test_random_agent_and_test_episodes_are_seeded():
    a, b = RandomAgent(), RandomAgent()
    a.reset(5)
    b.reset(5)
    assert [a.act(None) for _ in range(20)] == [b.act(None) for _ in range(20)]
    first = evaluate(FruitEnvConfig(), {"random": RandomAgent()}, training_seed=4, episodes=3)
    second = evaluate(FruitEnvConfig(), {"random": RandomAgent()}, training_seed=4, episodes=3)
    assert first == second and [r["seed"] for r in first] == [evaluation_seed(4, i) for i in range(3)]
    assert summarize(first)["episodes"] == 3
