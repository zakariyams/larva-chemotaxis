"""Receptor-channel observations, the poison source and per-receptor ORN input."""
from dataclasses import asdict
from uuid import uuid4

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from config import FruitEnvConfig
from environment import FruitEnv
from environment.receptors import RECEPTOR_TYPES, cosine, odor_profiles

POISON = dict(receptor_channels=21, poison_enabled=True, odor_similarity=0.8)


def test_defaults_keep_the_original_task():
    legacy = FruitEnv(FruitEnvConfig())
    observation, info = legacy.reset(seed=5)
    assert observation.shape == (2,) and info["poisoned"] is False
    assert legacy.debug_state()["poison_position"] is None
    # Receptor channels without poison keep the same episode layout (no extra RNG draws).
    channels = FruitEnv(FruitEnvConfig(receptor_channels=21))
    channels.reset(seed=5)
    assert channels.debug_state()["fruit_position"] == legacy.debug_state()["fruit_position"]
    assert channels.debug_state()["agent_position"] == legacy.debug_state()["agent_position"]


@pytest.mark.parametrize("similarity", [0.0, 0.5, 0.8, 0.95, 1.0])
def test_profiles_reach_requested_similarity(similarity):
    fruit, poison = odor_profiles(21, similarity, seed=0)
    assert fruit.max() == pytest.approx(1.0) and poison.max() == pytest.approx(1.0)
    assert (fruit >= 0).all() and (poison >= 0).all()
    base = cosine(*odor_profiles(21, 0.0, seed=0))
    assert cosine(fruit, poison) == pytest.approx(max(similarity, base), abs=1e-6)


def test_single_source_channels_follow_the_fruit_profile():
    env = FruitEnv(FruitEnvConfig(receptor_channels=21))
    check_env(env, skip_render_check=True)
    observation, _ = env.reset(seed=3)
    assert observation.shape == (42,)
    left, right = observation[:21], observation[21:]
    scalar = env.debug_state()["sensors"]
    assert np.allclose(left, np.clip(env.fruit_profile * scalar["left"], 0, 1), atol=1e-6)
    assert np.allclose(right, np.clip(env.fruit_profile * scalar["right"], 0, 1), atol=1e-6)


def test_channel_noise_matches_the_two_value_task():
    """Noise is per source and side, so one fruit over 21 channels carries the 2-value information."""
    legacy = FruitEnv(FruitEnvConfig(odor_noise_std=0.05))
    channels = FruitEnv(FruitEnvConfig(odor_noise_std=0.05, receptor_channels=21))
    a, _ = legacy.reset(seed=4)
    b, _ = channels.reset(seed=4)
    for action in [0, 1, 0, 0, 2, 0] * 5:
        assert np.allclose(b[:21], np.clip(channels.fruit_profile * a[0], 0, 1), atol=1e-6)
        assert np.allclose(b[21:], np.clip(channels.fruit_profile * a[1], 0, 1), atol=1e-6)
        a, *_ = legacy.step(action)
        b, *_ = channels.step(action)


@pytest.mark.parametrize("noise", [0.0, 0.05])
def test_channel_log_input_carries_exactly_the_two_value_input(noise):
    """Per-channel floors: log channel r = log profile[r] + the 2-value log input."""
    torch = pytest.importorskip("torch")
    from rl.sensory import arena_floor
    from rl.sensory_torch import LogOdorExtractor

    legacy = FruitEnv(FruitEnvConfig(odor_noise_std=noise))
    channels = FruitEnv(FruitEnvConfig(odor_noise_std=noise, receptor_channels=21))
    two = LogOdorExtractor(legacy.observation_space, arena_floor(legacy))
    many = LogOdorExtractor(channels.observation_space, arena_floor(channels))
    a, _ = legacy.reset(seed=8)
    b, _ = channels.reset(seed=8)
    for action in [0, 0, 1, 0, 2] * 8:
        x = two(torch.as_tensor(a)[None])[0].numpy()
        y = many(torch.as_tensor(b)[None])[0].numpy()
        offset = np.log(np.concatenate([channels.fruit_profile] * 2))
        assert np.allclose(y - offset, np.repeat(x, 21), atol=1e-4)
        a, *_ = legacy.step(action)
        b, *_ = channels.step(action)


def test_rule_follower_sums_channels_and_is_fooled_by_poison():
    from agents.odor_follow_agent import OdorFollowAgent
    from experiments.evaluate_baselines import evaluate_rule

    one = evaluate_rule(asdict(FruitEnvConfig()), 3, 20, OdorFollowAgent().deadband)
    channels = evaluate_rule(asdict(FruitEnvConfig(receptor_channels=21)), 3, 20, OdorFollowAgent().deadband)
    assert one == channels                    # same information, same episodes
    poisoned = evaluate_rule(asdict(FruitEnvConfig(**POISON)), 3, 20, OdorFollowAgent().deadband)
    assert poisoned["poison_rate"] > 0
    assert poisoned["success_rate"] + poisoned["poison_rate"] + poisoned["timeout_rate"] == pytest.approx(1.0)


def test_poison_is_separated_terminal_and_penalized():
    config = FruitEnvConfig(**POISON)
    env = FruitEnv(config)
    check_env(env, skip_render_check=True)
    for seed in range(50):
        env.reset(seed=seed)
        state = env.debug_state()
        gap = np.linalg.norm(np.subtract(state["fruit_position"], state["poison_position"]))
        assert gap >= config.source_separation
        assert state["distance_to_poison"] > config.fruit_radius
    env.reset(seed=1)
    env._state.agent_position = env._state.poison_position.copy()   # step onto the poison by turning in place
    _, reward, terminated, truncated, info = env.step(1)
    assert terminated and not truncated and info["poisoned"] and not info["target_reached"]
    assert reward == config.poison_reward


def test_poison_rejects_indistinguishable_or_cheap_setups():
    with pytest.raises(ValueError, match="receptor_channels"):
        FruitEnvConfig(poison_enabled=True)
    with pytest.raises(ValueError, match="timeout"):
        FruitEnvConfig(**POISON, poison_reward=-1.0)   # timeout costs -2, so poison would be an exit


pytest.importorskip("openpyxl")
from connectome.berck2016 import DATA_DIR, FILES  # noqa: E402

needs_data = pytest.mark.skipif(not all((DATA_DIR / f).is_file() for f in FILES.values()),
                                reason="Download eLife 14859 supplementary files 1 and 2 into data/raw/berck2016/")


@needs_data
def test_channel_r_drives_only_the_orn_of_receptor_r():
    import torch
    from connectome.graph import build_graph
    from connectome.policy import ConnectomeNet

    graph = build_graph("bio")
    for side, nodes in (("left", graph.orn_left), ("right", graph.orn_right)):
        assert [graph.names[i] for i in nodes] == [f"{r} ORN {side}" for r in RECEPTOR_TYPES]
    net = ConnectomeNet(graph, settle_steps=1)   # one step from rest: rates show the ORN drive only
    with torch.no_grad():
        base = torch.full((1, 42), -5.0)
        probe = base.clone()
        probe[0, 7] = 0.0                    # left channel 7 = receptor 42a
        net.readout = torch.arange(graph.n)
        changed = (net(probe) - net(base)).abs()[0] > 1e-6
    assert changed.nonzero().flatten().tolist() == [int(graph.orn_left[7])]


@needs_data
@pytest.mark.parametrize("agent", ["ppo_mlp", "ppo_bio"])
def test_training_reports_poison_outcomes(tmp_path, agent):
    from rl.experiment_store import read_json, write_json
    from rl.ppo_training import TrainingConfig, initial_status, train_run

    settings = TrainingConfig(total_timesteps=64, n_steps=32, batch_size=16, n_epochs=1,
                              evaluation_episodes=3, seed=7, agent=agent)
    write_json(tmp_path / "config.json", {"training": asdict(settings),
               "environment": asdict(FruitEnvConfig(max_steps=10, **{**POISON, "poison_reward": -5.0}))})
    write_json(tmp_path / "status.json", initial_status(uuid4().hex, settings))
    train_run(tmp_path)
    state = read_json(tmp_path / "status.json")
    assert state["status"] == "completed", state
    summary = state["evaluation"]["ppo"]
    assert summary["success_rate"] + summary["poison_rate"] + summary["timeout_rate"] == pytest.approx(1.0)
    assert "poisoned" in (tmp_path / "episodes.csv").read_text().splitlines()[0]


def test_informed_rule_with_one_source_acts_like_the_two_value_rule():
    from agents.odor_follow_agent import InformedFollowAgent, OdorFollowAgent

    two, channels = FruitEnv(FruitEnvConfig()), FruitEnv(FruitEnvConfig(receptor_channels=21))
    plain, informed = OdorFollowAgent(), InformedFollowAgent.for_env(channels)
    obs2, _ = two.reset(seed=11)
    obs21, _ = channels.reset(seed=11)
    for _ in range(100):
        action = plain.act(obs2)
        assert informed.act(obs21) == action  # demixing one source recovers the 2-value reading
        obs2, _, done, truncated, _ = two.step(action)
        obs21, *_ = channels.step(action)
        if done or truncated:
            break


def test_informed_rule_avoids_the_poison_the_follower_eats():
    from agents.odor_follow_agent import OdorFollowAgent
    from experiments.evaluate_baselines import evaluate_rule

    environment = asdict(FruitEnvConfig(**{**POISON, "odor_similarity": 0.95}))
    follower = evaluate_rule(environment, 3, 30, OdorFollowAgent().deadband)
    informed = evaluate_rule(environment, 3, 30, OdorFollowAgent().deadband, informed=True)
    assert informed["success_rate"] > follower["success_rate"]
    assert informed["poison_rate"] < follower["poison_rate"]


def test_informed_rule_needs_receptor_channels():
    from agents.odor_follow_agent import InformedFollowAgent

    with pytest.raises(ValueError):
        InformedFollowAgent.for_env(FruitEnv(FruitEnvConfig()))


def test_odor_pair_follows_the_training_seed_only_with_channels():
    from rl.ppo_training import tie_odor_pair

    assert tie_odor_pair(FruitEnvConfig(), 7) == FruitEnvConfig()   # no channels: arena unchanged
    tied = tie_odor_pair(FruitEnvConfig(**POISON), 7)
    assert tied.odor_profile_seed == 7
    a, b = FruitEnv(tie_odor_pair(FruitEnvConfig(**POISON), 1)), FruitEnv(tie_odor_pair(FruitEnvConfig(**POISON), 2))
    assert not np.allclose(a.fruit_profile, b.fruit_profile)
    assert cosine(a.fruit_profile, a.poison_profile) == pytest.approx(0.8, abs=1e-6)
    assert cosine(b.fruit_profile, b.poison_profile) == pytest.approx(0.8, abs=1e-6)


def test_dashboard_training_ties_the_odor_pair(tmp_path, monkeypatch):
    import training_api
    from dashboard_api import app
    from fastapi.testclient import TestClient
    from rl import experiment_store as store
    from rl.experiment_store import read_json

    class FakeProcess:
        pid = 1
        def __init__(self, *a, **k): pass
        def poll(self): return None

    monkeypatch.setattr(store, "RUNS", tmp_path)
    monkeypatch.setattr(training_api, "workers", {})
    monkeypatch.setattr(training_api.subprocess, "Popen", FakeProcess)
    environment = {"receptor_channels": 21, "poison_enabled": True, "odor_similarity": 0.8}
    response = TestClient(app).post("/api/training/runs", json={
        "environment": environment, "seeds": [4, 5], "total_timesteps": 2048, "evaluation_episodes": 1})
    assert response.status_code == 201, response.text
    seeds = sorted(read_json(path)["environment"]["odor_profile_seed"] for path in tmp_path.glob("*/config.json"))
    assert seeds == [4, 5]
