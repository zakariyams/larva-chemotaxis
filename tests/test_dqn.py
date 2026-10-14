"""DQN baseline: model shape, shared protocol, checkpoint reload, reproducibility and resume."""
from dataclasses import asdict
from uuid import uuid4

from agents.ppo_agent import PPOAgent
from config import FruitEnvConfig
from environment import FruitEnv
from rl.experiment_store import read_json, write_json
from rl.ppo_training import TrainingConfig, initial_status, train_run


def prepare_dqn(tmp_path, **overrides):
    settings = TrainingConfig(agent="dqn_mlp", total_timesteps=64, n_steps=32, batch_size=16,
                              evaluation_episodes=3, seed=7, dqn_learning_starts=16,
                              dqn_target_update_interval=16, **overrides)
    write_json(tmp_path / "config.json", {"agent": "dqn_mlp", "training": asdict(settings),
               "environment": asdict(FruitEnvConfig(max_steps=10))})
    write_json(tmp_path / "status.json", initial_status(uuid4().hex, settings))
    return settings


def test_dqn_trains_reloads_and_shares_the_protocol(tmp_path):
    import torch
    from stable_baselines3 import DQN
    from rl.dqn import build_dqn
    from rl.sensory_torch import LogOdorExtractor

    model = build_dqn(FruitEnv(FruitEnvConfig(seed=3)), TrainingConfig(agent="dqn_mlp"))
    assert isinstance(model, DQN)
    assert isinstance(model.policy.q_net.features_extractor, LogOdorExtractor)
    assert [m.out_features for m in model.policy.q_net.q_net if isinstance(m, torch.nn.Linear)] == [64, 64, 3]
    assert any(isinstance(m, torch.nn.Tanh) for m in model.policy.q_net.q_net)

    settings = prepare_dqn(tmp_path)
    train_run(tmp_path)
    state = read_json(tmp_path / "status.json")
    assert state["status"] == "completed", state
    assert state["timesteps"] == state["planned_timesteps"] == 64
    assert (tmp_path / "replay_buffer.pkl").is_file()
    agent = PPOAgent()
    agent.load(tmp_path / "model.zip", agent="dqn_mlp")
    assert isinstance(agent.model, DQN)
    observation, _ = FruitEnv().reset(seed=1)
    assert agent.act(observation) in (0, 1, 2)
    summary = read_json(tmp_path / "evaluation.json")["summary"]
    assert set(summary) == {"ppo", "ppo_stochastic", "random"}
    assert summary["ppo"]["episodes"] == settings.evaluation_episodes


def test_dqn_evaluation_is_reproducible_and_resumes(tmp_path):
    first, second = tmp_path / "a", tmp_path / "b"
    for directory in (first, second):
        directory.mkdir()
        prepare_dqn(directory)
        train_run(directory)
    assert (read_json(first / "evaluation.json")["episodes"]
            == read_json(second / "evaluation.json")["episodes"])

    manifest = read_json(first / "config.json")
    manifest["training"]["total_timesteps"] = 128
    write_json(first / "config.json", manifest)
    train_run(first, resume=True)
    state = read_json(first / "status.json")
    assert state["status"] == "completed", state
    assert state["resumed_from"] == 64 and state["timesteps"] == 128
