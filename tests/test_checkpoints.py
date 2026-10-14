"""Periodic checkpoints and resuming interrupted or stopped runs."""
import csv
from dataclasses import asdict
from uuid import uuid4

from fastapi.testclient import TestClient

from config import FruitEnvConfig
from rl import experiment_store as store
from rl import ppo_training
from rl.experiment_store import read_json, write_json
from rl.ppo_training import TrainingConfig, initial_status, train_run


def prepare(directory, total=128, every=64):
    settings = TrainingConfig(total_timesteps=total, n_steps=32, batch_size=16, n_epochs=1,
                              evaluation_episodes=2, seed=3, checkpoint_every=every)
    write_json(directory / "config.json", {"agent": "ppo_mlp", "training": asdict(settings),
               "environment": asdict(FruitEnvConfig(max_steps=10))})
    write_json(directory / "status.json", initial_status(uuid4().hex, settings))
    return settings


def episode_rows(directory):
    with (directory / "episodes.csv").open(newline="", encoding="utf-8") as file:
        return list(csv.reader(file))


def test_checkpoints_are_saved_during_training(tmp_path, monkeypatch):
    prepare(tmp_path)
    saved = []
    real_save = ppo_training.save_checkpoint
    monkeypatch.setattr(ppo_training, "save_checkpoint",
                        lambda model, directory: (saved.append(model.num_timesteps), real_save(model, directory)))
    train_run(tmp_path)
    state = read_json(tmp_path / "status.json")
    assert state["status"] == "completed"
    assert saved[0] == 64 and saved[-1] == 128          # one mid-run checkpoint, then the final save
    assert state["checkpoint_timesteps"] == 128
    assert not (tmp_path / "model.partial.zip").exists()


def test_resume_continues_from_checkpoint_and_trims_later_episodes(tmp_path):
    from stable_baselines3 import PPO
    prepare(tmp_path, total=64, every=0)
    train_run(tmp_path)
    before = PPO.load(str(tmp_path / "model.zip"))._n_updates
    # Pretend the run was meant to be longer and crashed after logging one more episode.
    manifest = read_json(tmp_path / "config.json")
    manifest["training"]["total_timesteps"] = 128
    write_json(tmp_path / "config.json", manifest)
    state = read_json(tmp_path / "status.json")
    state.update(status="training", evaluation=None)
    write_json(tmp_path / "status.json", state)
    (tmp_path / "evaluation.json").unlink()
    with (tmp_path / "episodes.csv").open("a", newline="", encoding="utf-8") as file:
        file.write("999,9999,-2.0,10,False\n")

    train_run(tmp_path, resume=True)
    state = read_json(tmp_path / "status.json")
    assert state["status"] == "completed", state
    assert state["timesteps"] == 128 and state["resumed_from"] == 64 and state["resume_count"] == 1
    assert PPO.load(str(tmp_path / "model.zip"))._n_updates > before
    rows = episode_rows(tmp_path)
    assert rows[0] == ["episode", "timesteps", "reward", "steps", "success", "poisoned"]
    assert all(row[0] != "episode" for row in rows[1:])            # exactly one header
    assert [int(r[0]) for r in rows[1:]] == list(range(1, len(rows)))  # numbering continues
    assert all(int(r[1]) <= 128 for r in rows[1:])                   # the post-checkpoint row was dropped
    assert (tmp_path / "evaluation.json").is_file()


def test_resume_without_checkpoint_fails_clearly(tmp_path):
    prepare(tmp_path)
    train_run(tmp_path, resume=True)
    state = read_json(tmp_path / "status.json")
    assert state["status"] == "failed" and "checkpoint" in state["message"]


def test_resume_endpoint(tmp_path, monkeypatch):
    from dashboard_api import app
    import training_api

    started = []

    class FakeProcess:
        pid = 555
        def __init__(self, args, **kwargs): started.append(args)
        def poll(self): return None

    monkeypatch.setattr(store, "RUNS", tmp_path)
    monkeypatch.setattr(training_api, "workers", {})
    monkeypatch.setattr(training_api, "process_alive", lambda pid: False)
    monkeypatch.setattr(training_api.subprocess, "Popen", FakeProcess)
    client = TestClient(app)

    def make(status, checkpoint=True):
        run_id = uuid4().hex
        directory = tmp_path / run_id
        directory.mkdir()
        prepare(directory)
        state = read_json(directory / "status.json")
        state["status"] = status
        write_json(directory / "status.json", state)
        if checkpoint:
            (directory / "model.zip").write_bytes(b"checkpoint")
        return run_id, directory

    done, _ = make("completed")
    assert client.post(f"/api/training/runs/{done}/resume").status_code == 409
    empty, _ = make("stopped", checkpoint=False)
    assert client.post(f"/api/training/runs/{empty}/resume").status_code == 409
    stopped, directory = make("stopped")
    (directory / "STOP").touch()
    response = client.post(f"/api/training/runs/{stopped}/resume")
    assert response.status_code == 200, response.text
    assert not (directory / "STOP").exists()
    assert read_json(directory / "status.json")["status"] == "queued"
    assert "--resume" in started[-1] and str(directory) in started[-1]
    crashed, _ = make("training")          # worker gone, so it reads as interrupted
    assert client.post(f"/api/training/runs/{crashed}/resume").status_code == 409   # another run is now active
