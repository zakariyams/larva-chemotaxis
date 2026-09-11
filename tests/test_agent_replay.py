"""Arena agent selection and replay of saved PPO checkpoints."""
from dataclasses import asdict
from uuid import uuid4

from fastapi.testclient import TestClient

from config import FruitEnvConfig
from dashboard_api import app
from rl import experiment_store as store
from rl.ppo_training import TrainingConfig, initial_status, train_run
import training_api

client = TestClient(app)


def trained_run(tmp_path):
    run_id = uuid4().hex
    directory = tmp_path / run_id
    directory.mkdir()
    settings = TrainingConfig(total_timesteps=64, n_steps=32, batch_size=16, n_epochs=1, evaluation_episodes=2, seed=5)
    store.write_json(directory / "config.json", {"agent": "ppo_mlp", "training": asdict(settings),
                     "environment": asdict(FruitEnvConfig(max_steps=10))})
    store.write_json(directory / "status.json", initial_status(run_id, settings))
    train_run(directory)
    return run_id


def test_agent_catalog_readiness_follows_connectome_data(monkeypatch):
    import agents.catalog as catalog
    for available, expected in ((True, "ready"), (False, "planned")):
        monkeypatch.setattr(catalog, "connectome_data_available", lambda: available)
        agents = {agent["id"]: agent for agent in client.get("/api/agents").json()["agents"]}
        assert agents["random"]["status"] == agents["ppo_mlp"]["status"] == "ready"
        assert agents["ppo_bio"]["status"] == agents["ppo_random_graph"]["status"] == expected


def test_replay_saved_checkpoint_in_arena(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "RUNS", tmp_path)
    monkeypatch.setattr(training_api, "workers", {})
    run_id = trained_run(tmp_path)
    listed = client.get("/api/training/runs").json()["runs"][0]
    assert listed["agent"] == "ppo_mlp" and listed["sensory_transform"] == "log"
    assert listed["environment"]["max_steps"] == 10 and abs(listed["environment"]["turn_angle_degrees"] - 15) < 1e-6

    session = client.post("/api/sessions", json=listed["environment"]).json()
    assert session["controller"]["kind"] == "random"
    sid = session["session_id"]
    for deterministic in (True, False):
        loaded = client.post(f"/api/sessions/{sid}/agent",
                             json={"kind": "ppo_mlp", "run_id": run_id, "deterministic": deterministic})
        assert loaded.status_code == 200, loaded.text
        assert loaded.json()["controller"] == {"kind": "ppo_mlp", "label": "PPO · MLP", "run_id": run_id,
                                               "deterministic": deterministic, "sensory_transform": "log"}
        stepped = client.post(f"/api/sessions/{sid}/step", json={"action": None}).json()
        assert stepped["last_action"] in (0, 1, 2)
        client.post(f"/api/sessions/{sid}/reset", json={"seed": 1})
    assert client.post(f"/api/sessions/{sid}/agent", json={"kind": "random"}).json()["controller"]["kind"] == "random"
    client.delete(f"/api/sessions/{sid}")


def test_agent_selection_errors(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "RUNS", tmp_path)
    sid = client.post("/api/sessions", json={"observation_mode": "position"}).json()["session_id"]
    assert client.post(f"/api/sessions/{sid}/agent", json={"kind": "ppo_bio"}).status_code == 422
    assert client.post(f"/api/sessions/{sid}/agent", json={"kind": "ppo_mlp"}).status_code == 422
    assert client.post(f"/api/sessions/{sid}/agent", json={"kind": "ppo_mlp", "run_id": uuid4().hex}).status_code == 404
    run_id = trained_run(tmp_path)
    # Trained policies read odor; the position-debug arena is refused.
    assert client.post(f"/api/sessions/{sid}/agent", json={"kind": "ppo_mlp", "run_id": run_id}).status_code == 409
    client.delete(f"/api/sessions/{sid}")
