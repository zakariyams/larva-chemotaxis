from agents import RandomAgent
from config import FruitEnvConfig
from environment import FruitEnv
from rl import EpisodeRunner


def test_random_agent_runner_completes_episode() -> None:
    env = FruitEnv(FruitEnvConfig(max_steps=4, odor_enabled=False))
    agent = RandomAgent(env.action_space, seed=11)
    result = EpisodeRunner(env, agent).run_episode(seed=11)

    assert 1 <= result.steps <= 4
    assert result.terminated or result.truncated
    assert result.target_reached == result.terminated
    env.close()

