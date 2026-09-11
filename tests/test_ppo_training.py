"""Exercise real PPO updates, serialization, evaluation isolation and cancellation."""
from dataclasses import asdict
from uuid import uuid4

from agents.ppo_agent import PPOAgent
from config import FruitEnvConfig
from environment import FruitEnv
from rl.experiment_store import read_json, write_json
from rl.ppo_training import TrainingConfig, initial_status, train_run


def prepare(tmp_path, *, stop=False):
    settings = TrainingConfig(total_timesteps=64, n_steps=32, batch_size=16,
                              n_epochs=1, evaluation_episodes=3, seed=7)
    write_json(tmp_path / "config.json", {"training": asdict(settings),
               "environment": asdict(FruitEnvConfig(max_steps=10))})
    write_json(tmp_path / "status.json", initial_status(uuid4().hex, settings))
    if stop:
        (tmp_path / "STOP").touch()
    return settings


def test_real_ppo_checkpoint_and_paired_evaluation(tmp_path):
    settings = prepare(tmp_path)
    train_run(tmp_path)
    state = read_json(tmp_path / "status.json")
    assert state["status"] == "completed", state
    assert state["timesteps"] == 64
    agent = PPOAgent()
    agent.load(tmp_path / "model.zip")
    assert agent.model._n_updates == 2
    env = FruitEnv()
    observation, _ = env.reset(seed=1)
    assert observation.shape == (2,)
    assert agent.act(observation) in (0, 1, 2)
    second = PPOAgent()
    second.load(tmp_path / "model.zip")
    assert agent.act(observation) == second.act(observation)
    rows = read_json(tmp_path / "evaluation.json")["episodes"]
    ppo = [row for row in rows if row["policy"] == "ppo"]
    random = [row for row in rows if row["policy"] == "random"]
    assert len(ppo) == settings.evaluation_episodes
    assert [r["seed"] for r in ppo] == [r["seed"] for r in random]
    assert all(r["seed"] >= 1_000_000_000 for r in rows)
    assert (tmp_path / "episodes.csv").is_file()


def test_stop_saves_policy_without_claiming_evaluation(tmp_path):
    prepare(tmp_path, stop=True)
    train_run(tmp_path)
    state = read_json(tmp_path / "status.json")
    assert state["status"] == "stopped"
    assert state["checkpoint"] is True
    assert not (tmp_path / "evaluation.json").exists()


def test_position_debug_fails_explicitly(tmp_path):
    prepare(tmp_path)
    manifest = read_json(tmp_path / "config.json")
    manifest["environment"]["observation_mode"] = "position"
    write_json(tmp_path / "config.json", manifest)
    train_run(tmp_path)
    state = read_json(tmp_path / "status.json")
    assert state["status"] == "failed"
    assert "odor" in state["message"]
