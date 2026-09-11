from dataclasses import asdict
from uuid import uuid4

from fastapi.testclient import TestClient

from dashboard_api import app
from rl import experiment_store as store
from rl.ppo_training import TrainingConfig, initial_status
import training_api


def test_training_api_validation_artifacts_and_recovery(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "RUNS", tmp_path)
    monkeypatch.setattr(training_api, "workers", {})
    monkeypatch.setattr(training_api, "process_alive", lambda pid: False)
    client = TestClient(app)
    assert client.post("/api/training/runs", json={"environment": {"observation_mode": "position"}}).status_code == 422
    assert client.post("/api/training/runs", json={"environment": {}, "seed": -1}).status_code == 422
    run_id = uuid4().hex
    directory = tmp_path / run_id
    directory.mkdir()
    state = initial_status(run_id, TrainingConfig())
    state["managed_by_api"] = True
    store.write_json(directory / "status.json", state)
    store.write_json(directory / "config.json", {"training": asdict(TrainingConfig())})
    result = client.get("/api/training/runs").json()
    assert result["runs"][0]["status"] == "interrupted"
    assert not (directory / "STOP").exists()
    assert store.read_json(directory / "status.json") == state
    assert client.get(f"/api/training/runs/{run_id}/files/config.json").status_code == 200
    assert client.get(f"/api/training/runs/{run_id}/files/secrets.txt").status_code == 404
    assert client.get("/api/training/runs/invalid/files/config.json").status_code == 404
    assert client.post(f"/api/training/runs/{run_id}/stop").status_code == 200
    assert (directory / "STOP").exists()


def test_observing_another_servers_run_never_stops_it(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "RUNS", tmp_path)
    monkeypatch.setattr(training_api, "workers", {})
    monkeypatch.setattr(training_api, "process_alive", lambda pid: pid in (123, 456))
    client = TestClient(app)
    run_id = uuid4().hex
    directory = tmp_path / run_id
    directory.mkdir()
    state = initial_status(run_id, TrainingConfig())
    state.update(managed_by_api=True, server_pid=123)
    for phase in ("queued", "training", "evaluating"):
        state["status"] = phase
        if phase != "queued":
            state["worker_pid"] = 456
        store.write_json(directory / "status.json", state)
        before = (directory / "status.json").read_bytes()
        for _ in range(3):
            result = client.get("/api/training/runs").json()["runs"][0]
            assert result["status"] == phase
            assert not (directory / "STOP").exists()
            assert (directory / "status.json").read_bytes() == before
        assert client.post("/api/training/runs", json={"environment": {}}).status_code == 409


def test_worker_survives_owner_server_exit(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "RUNS", tmp_path)
    monkeypatch.setattr(training_api, "workers", {})
    monkeypatch.setattr(training_api, "process_alive", lambda pid: pid == 456)
    run_id = uuid4().hex
    directory = tmp_path / run_id
    directory.mkdir()
    state = initial_status(run_id, TrainingConfig())
    state.update(status="training", server_pid=123, worker_pid=456)
    store.write_json(directory / "status.json", state)
    assert TestClient(app).get("/api/training/runs").json()["runs"][0]["status"] == "training"
    assert not (directory / "STOP").exists()


def test_single_worker_conflict(tmp_path, monkeypatch):
    class Running:
        def poll(self):
            return None
    monkeypatch.setattr(store, "RUNS", tmp_path)
    monkeypatch.setattr(training_api, "workers", {"existing": Running()})
    client = TestClient(app)
    assert client.post("/api/training/runs", json={"environment": {}}).status_code == 409
