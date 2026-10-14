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
    sampled = [row for row in rows if row["policy"] == "ppo_stochastic"]
    random = [row for row in rows if row["policy"] == "random"]
    assert len(ppo) == settings.evaluation_episodes
    assert [r["seed"] for r in ppo] == [r["seed"] for r in sampled] == [r["seed"] for r in random]
    assert set(read_json(tmp_path / "evaluation.json")["summary"]) == {"ppo", "ppo_stochastic", "random"}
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


def test_log_odor_sensory_stage_is_default_and_parameter_free():
    import numpy as np
    import torch
    from rl.ppo_training import build_model
    from rl.sensory import log_odor
    from rl.sensory_torch import LogOdorExtractor

    env = FruitEnv(FruitEnvConfig(seed=3))
    model = build_model(env, TrainingConfig(n_steps=32, batch_size=16))
    extractor = model.policy.features_extractor
    assert isinstance(extractor, LogOdorExtractor)
    assert sum(p.numel() for p in extractor.parameters()) == 0
    readings = np.array([[0.0, 1e-9], [0.05, 0.9]], dtype=np.float32)
    assert np.allclose(extractor(torch.as_tensor(readings)).numpy(), log_odor(readings, extractor.floor), atol=1e-6)


def test_odor_floor_follows_arena_and_noise(tmp_path):
    import math

    from rl.ppo_training import algorithm_class, build_model
    from rl.sensory import ODOR_FLOOR, odor_floor

    default = odor_floor(FruitEnvConfig())
    assert math.isclose(default, math.exp(-0.5 * math.hypot(9.5, 9.5)))  # weakest real reading, ~1.2e-3
    assert odor_floor(FruitEnvConfig(arena_width=20, arena_height=20)) < 1e-5
    assert odor_floor(FruitEnvConfig(arena_width=20, arena_height=20, odor_noise_std=0.01)) == 0.01
    for agent in ("ppo_mlp", "dqn_mlp"):
        env = FruitEnv(FruitEnvConfig(seed=3, odor_noise_std=0.02))
        model = build_model(env, TrainingConfig(n_steps=32, batch_size=16, agent=agent))
        model.save(str(tmp_path / agent))
        loaded = algorithm_class(agent).load(str(tmp_path / agent), device="cpu")
        policy = loaded.policy.q_net if agent == "dqn_mlp" else loaded.policy
        assert policy.features_extractor.floor == 0.02
    from rl.sensory_torch import LogOdorExtractor
    assert LogOdorExtractor(FruitEnv().observation_space).floor == ODOR_FLOOR  # pre-change checkpoints


def test_linear_ablation_and_injected_graph_policy_kwargs():
    import pytest
    from rl.ppo_training import build_model
    from rl.sensory_torch import LogOdorExtractor

    env = FruitEnv(FruitEnvConfig(seed=3))
    linear = build_model(env, TrainingConfig(n_steps=32, batch_size=16, sensory_transform="linear"))
    assert not isinstance(linear.policy.features_extractor, LogOdorExtractor)
    # A future graph policy passes its own kwargs and still receives the shared sensory stage.
    custom = build_model(env, TrainingConfig(n_steps=32, batch_size=16), policy_kwargs={"net_arch": [8]})
    assert isinstance(custom.policy.features_extractor, LogOdorExtractor)
    with pytest.raises(ValueError):
        TrainingConfig(sensory_transform="sqrt")
