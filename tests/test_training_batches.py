"""Run grading, deletion, learning curves and multi-run batches."""
from dataclasses import asdict
from uuid import uuid4

from fastapi.testclient import TestClient

from config import FruitEnvConfig
from dashboard_api import app
from experiments.train_ppo import parse_environment, run_batch
from rl import experiment_store as store
from rl.grading import grade_runs
from rl.ppo_training import TrainingConfig, initial_status
import training_api

client = TestClient(app)
ENV = {"target_reward": 1.0, "arena_width": 10.0, "seed": 1}


def evaluated(ppo, sampled, random, episodes=100, seed=1):
    evaluation = {"ppo": {"episodes": episodes, "success_rate": 0.1, "mean_reward": ppo},
                  "random": {"episodes": episodes, "success_rate": 0.05, "mean_reward": random}}
    if sampled is not None:
        evaluation["ppo_stochastic"] = {"episodes": episodes, "success_rate": 0.8, "mean_reward": sampled}
    return {"environment": {**ENV, "seed": seed}, "evaluation": evaluation}


def test_grades_pool_random_across_seeds_and_use_best_mode():
    graded = grade_runs([evaluated(-1.48, -0.32, -1.89), evaluated(-1.82, None, -1.82, 50, seed=42),
                         evaluated(0.5, 0.62, -1.88, seed=5), {"environment": ENV, "evaluation": None}])
    labels = [run["grade"] and run["grade"]["label"] for run in graded]
    assert labels == ["Good", "Bad", "Really good", None]
    assert graded[0]["grade"]["mode"] == "sampled" and graded[1]["grade"]["mode"] == "most_likely"
    assert graded[0]["grade"]["random_episodes"] == 250  # pooled over all seeds in this arena
    other_arena = grade_runs([{**evaluated(0.0, None, -1.0), "environment": {**ENV, "arena_width": 20.0}}])
    assert other_arena[0]["grade"]["random_episodes"] == 100


def make_run(tmp_path, status="completed", batch_id=None, rows=None):
    run_id = uuid4().hex
    directory = tmp_path / run_id
    directory.mkdir()
    settings = TrainingConfig(total_timesteps=64, n_steps=32, batch_size=16, n_epochs=1, evaluation_episodes=2)
    state = {**initial_status(run_id, settings), "status": status}
    if batch_id:
        state["batch_id"] = batch_id
    store.write_json(directory / "status.json", state)
    store.write_json(directory / "config.json", {"agent": "ppo_mlp", "training": asdict(settings),
                     "environment": asdict(FruitEnvConfig(max_steps=10))})
    if rows:
        lines = ["episode,timesteps,reward,success"] + [f"{i + 1},{10 * (i + 1)},{r},{s}" for i, (r, s) in enumerate(rows)]
        (directory / "episodes.csv").write_text("\n".join(lines) + "\n3,30,0.5", encoding="utf-8")
    return run_id, directory


def test_learning_curve_is_rolling_and_tolerates_partial_lines(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "RUNS", tmp_path)
    run_id, _ = make_run(tmp_path, rows=[(-2.0, False), (1.0, True), (1.0, True), (-2.0, False)])
    curve = client.get(f"/api/training/runs/{run_id}/curve?window=2").json()
    assert curve["episodes"] == 4  # the malformed last line is skipped
    assert [p["success"] for p in curve["points"]] == [0.0, 0.5, 1.0, 0.5]
    assert [p["t"] for p in curve["points"]] == [10, 20, 30, 40]


def test_delete_one_and_clear_all(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "RUNS", tmp_path)
    monkeypatch.setattr(training_api, "workers", {})
    monkeypatch.setattr(training_api, "process_alive", lambda pid: True)
    first, first_dir = make_run(tmp_path)
    make_run(tmp_path)
    assert client.delete(f"/api/training/runs/{first}").json() == {"deleted": 1}
    assert not first_dir.exists()
    active, _ = make_run(tmp_path, status="training")
    assert client.delete(f"/api/training/runs/{active}").status_code == 409
    assert client.delete("/api/training/runs").status_code == 409
    monkeypatch.setattr(training_api, "process_alive", lambda pid: False)  # worker gone: interrupted
    assert client.delete("/api/training/runs").json() == {"deleted": 2}
    assert list(tmp_path.iterdir()) == []


class FakeProcess:
    pid = 4242

    def __init__(self, args, **kwargs):
        self.args = args

    def poll(self):
        return None


def test_batch_queues_every_seed_and_sensory_input_in_one_worker(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "RUNS", tmp_path)
    monkeypatch.setattr(training_api, "workers", {})
    monkeypatch.setattr(training_api, "process_alive", lambda pid: pid == FakeProcess.pid)
    started = []
    monkeypatch.setattr(training_api.subprocess, "Popen", lambda args, **kw: started.append(args) or FakeProcess(args))
    response = client.post("/api/training/runs", json={"environment": {}, "seeds": [0, 1], "sensory_transform": "both"})
    assert response.status_code == 201, response.text
    runs = response.json()["runs"]
    assert [(r["id"] in " ".join(started[0])) for r in runs] == [True] * 4
    configs = [store.read_json(tmp_path / r["id"] / "config.json")["training"] for r in runs]
    assert [(c["sensory_transform"], c["seed"]) for c in configs] == [("linear", 0), ("linear", 1), ("log", 0), ("log", 1)]
    listed = client.get("/api/training/runs").json()["runs"]
    assert {r["status"] for r in listed} == {"queued"} and {r["worker_pid"] for r in listed} == {FakeProcess.pid}
    assert client.post("/api/training/runs", json={"environment": {}}).status_code == 409
    client.post(f"/api/training/runs/{runs[0]['id']}/stop")
    assert all((tmp_path / r["id"] / "STOP").exists() for r in runs)
    too_many = {"environment": {}, "seeds": list(range(10)), "sensory_transform": "both"}
    monkeypatch.setattr(training_api, "workers", {})
    monkeypatch.setattr(training_api, "process_alive", lambda pid: False)
    assert client.post("/api/training/runs", json=too_many).status_code == 201  # exactly 20 is allowed


def test_run_batch_trains_in_order_and_cancels_stopped_waiting_runs(tmp_path):
    _, trained = make_run(tmp_path, status="queued")
    _, cancelled = make_run(tmp_path, status="queued")
    (cancelled / "STOP").touch()
    assert run_batch([trained, cancelled]) is True
    assert store.read_json(trained / "status.json")["status"] == "completed"
    state = store.read_json(cancelled / "status.json")
    assert state["status"] == "stopped" and "before training" in state["message"]


def test_environment_override_parses_field_types() -> None:
    import argparse

    import pytest

    assert parse_environment("odor_noise_std=0.02") == ("odor_noise_std", 0.02)
    assert parse_environment("max_steps=300") == ("max_steps", 300)
    assert parse_environment("odor_enabled=false") == ("odor_enabled", False)
    for bad in ("seed=1", "unknown=1", "odor_noise_std", "odor_enabled=maybe"):
        with pytest.raises(argparse.ArgumentTypeError):
            parse_environment(bad)
