"""Presentation adapters must reproduce the existing evaluation, including noise."""
from dataclasses import asdict

import numpy as np
import pytest
import torch

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from agents import InformedFollowAgent, OdorFollowAgent, RandomAgent, TrainedAgent
from dashboard import server
from environment import FruitEnv, FruitEnvConfig
from rl.config import TrainingConfig
from rl.evaluation import evaluation_seed, run_episode
from rl.models import build_model
from rl.storage import write_json

client = TestClient(server.app)


@pytest.fixture(autouse=True)
def clear_replays():
    server.replay.cache_clear()
    yield
    server.replay.cache_clear()


@pytest.mark.parametrize("agent_class", [RandomAgent, OdorFollowAgent, InformedFollowAgent.for_env])
@pytest.mark.parametrize("noise", [0.0, 0.02])
def test_recorded_frames_match_current_evaluation(agent_class, noise):
    config = FruitEnvConfig(seed=100, odor_profile_seed=100, odor_noise_std=noise)
    first, second = FruitEnv(config), FruitEnv(config)
    def agent(env):
        return agent_class(env) if agent_class == InformedFollowAgent.for_env else agent_class()
    expected = run_episode(first, agent(first), evaluation_seed(100, 0), trace=True)
    actual = server.record_episode(second, agent(second), expected["seed"])
    assert actual["frames"][-1]["total_reward"] == expected["reward"]
    assert len(actual["frames"]) == expected["steps"] + 1
    assert np.array_equal([frame["agent_position"] for frame in actual["frames"]], expected["path"])
    assert (actual["outcome"] == "fruit") == expected["success"]
    assert (actual["outcome"] == "poison") == expected["poisoned"]
    # Re-run the recorded actions: observations must match exactly, even with noise.
    observation, _ = first.reset(seed=expected["seed"])
    assert observation.tolist() == actual["frames"][0]["observation"]
    for frame in actual["frames"][1:]:
        observation, *_ = first.step(frame["action"])
        assert observation.tolist() == frame["observation"]


def test_public_replay_is_reproducible_and_restores_global_rngs():
    numpy_before, torch_before = np.random.get_state(), torch.random.get_rng_state().clone()
    first = client.get("/api/replay?agent=random&seed=104&episode=3")
    assert first.status_code == 200
    server.replay.cache_clear()
    assert client.get("/api/replay?agent=random&seed=104&episode=3").json() == first.json()
    assert np.array_equal(np.random.get_state()[1], numpy_before[1])
    assert np.random.get_state()[2:] == numpy_before[2:]
    assert torch.equal(torch.random.get_rng_state(), torch_before)
    assert first.json()["seed"] == evaluation_seed(104, 3)


@pytest.mark.parametrize("query", ["seed=-1", "seed=1000000", "episode=1000", "episode=-1", "seed=1.5", "agent=missing", "run_id=../../README"])
def test_api_rejects_invalid_inputs(query):
    assert client.get(f"/api/replay?{query}").status_code == 422


def test_catalog_does_not_offer_missing_checkpoints(monkeypatch):
    monkeypatch.setattr(server, "load_runs", lambda: [])
    data = client.get("/api/catalog").json()
    assert data["runs"] == []
    assert [a["id"] for a in data["agents"] if a["available"]] == ["informed_rule", "odor_rule", "random"]
    assert client.get("/api/replay?agent=ppo_bio").status_code == 404


@pytest.mark.parametrize("kind", ["ppo_mlp", "ppo_bio", "ppo_random_graph", "dqn_mlp"])
def test_saved_models_use_their_saved_arena_and_seed(tmp_path, monkeypatch, kind):
    config = FruitEnvConfig(seed=7, odor_profile_seed=7, max_steps=8, odor_noise_std=0.01)
    settings = TrainingConfig(agent=kind, seed=7, n_steps=32, batch_size=16)
    model = build_model(FruitEnv(config), settings)
    model.save(tmp_path / "model.zip")
    write_json(tmp_path / "config.json", {"environment": asdict(config), "training": asdict(settings)})
    monkeypatch.setattr(server, "load_runs", lambda: [{"status": "completed", "id": "test-run", "agent": kind,
        "directory": tmp_path, "seed": 7, "experiment": "test", "timesteps": 0}])
    available = client.get("/api/catalog").json()
    assert next(a for a in available["agents"] if a["id"] == kind)["available"]
    for deterministic in (False, True):
        actual = client.get(f"/api/replay?agent={kind}&run_id=test-run&seed=100&episode=2&deterministic={str(deterministic).lower()}")
        assert actual.status_code == 200, actual.text
        data = actual.json()
        expected = run_episode(FruitEnv(config), TrainedAgent.load(tmp_path / "model.zip", kind, deterministic), evaluation_seed(7, 2), trace=True)
        assert data["training_seed"] == 7
        assert data["config"] == asdict(config)
        assert data["frames"][-1]["total_reward"] == expected["reward"]
        assert np.array_equal([f["agent_position"] for f in data["frames"]], expected["path"])
    # A run ID cannot accidentally load a model of another algorithm.
    different = "dqn_mlp" if kind != "dqn_mlp" else "ppo_mlp"
    assert client.get(f"/api/replay?agent={different}&run_id=test-run").status_code == 404


def test_static_assets_and_published_results_are_served_without_exposing_runs():
    assert client.get("/").status_code == 200
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/api/results").json() == server.read_json(server.REPORT / "summary.json")
    assert client.get("/figures/heldout.png").headers["content-type"] == "image/png"
    assert client.get("/data/runs").status_code == 404
    assert client.post("/api/training").status_code == 404


def test_run_details_read_saved_evaluation_and_boolean_training_log(tmp_path, monkeypatch):
    (tmp_path / "model.zip").touch()
    (tmp_path / "episodes.csv").write_text("episode,timesteps,reward,steps,success,poisoned\n1,10,-0.1,10,False,False\n2,20,0.9,10,True,False\n", encoding="utf-8")
    evaluation = {"ppo_stochastic": {"success_rate": 0.9}}
    monkeypatch.setattr(server, "load_runs", lambda: [{"status": "completed", "id": "test-run", "agent": "ppo_mlp", "directory": tmp_path, "evaluation": evaluation}])
    result = client.get("/api/runs/test-run")
    assert result.status_code == 200
    assert result.json() == {"evaluation": evaluation, "curve": [[10, 0.0], [20, 0.5]]}
    assert client.get("/api/runs/missing").status_code == 404
