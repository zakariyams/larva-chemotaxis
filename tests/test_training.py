"""Training runs end to end: PPO and DQN models, the log-odor stage, evaluation, checkpoints and resuming."""
import csv

import numpy as np
import pytest
import torch

from conftest import make_run
from environment import FruitEnv, FruitEnvConfig
from rl import training
from rl.config import TrainingConfig, plan_run, training_config_from_dict
from rl.evaluation import GREEDY, RANDOM, RUN_POLICIES, SAMPLED
from rl.models import build_model, load_model
from rl.sensory import arena_floors, log_odor, odor_floor
from rl.sensory_torch import LogOdorExtractor
from rl.storage import read_json, write_json
from rl.training import train_run


def test_ppo_run_trains_saves_and_evaluates_on_paired_episodes(tmp_path):
    settings = make_run(tmp_path)
    train_run(tmp_path)
    state = read_json(tmp_path / "status.json")
    assert state["status"] == "completed", state
    assert state["timesteps"] == 64
    model = load_model(tmp_path / "model.zip", "ppo_mlp")
    assert model._n_updates == 2
    rows = read_json(tmp_path / "evaluation.json")["episodes"]
    seeds = {name: [r["seed"] for r in rows if r["policy"] == name] for name in RUN_POLICIES}
    assert len(seeds[GREEDY]) == settings.evaluation_episodes
    assert seeds[GREEDY] == seeds[SAMPLED] == seeds[RANDOM]   # every policy plays the same test episodes
    assert all(seed >= 1_000_000_000 for seed in seeds[GREEDY])   # never a training seed
    assert set(state["evaluation"]) == set(RUN_POLICIES)
    assert "poisoned" in (tmp_path / "episodes.csv").read_text().splitlines()[0]


def test_dqn_model_shape_training_and_reproducibility(tmp_path):
    from stable_baselines3 import DQN

    model = build_model(FruitEnv(FruitEnvConfig(seed=3)), TrainingConfig(agent="dqn_mlp"))
    assert isinstance(model, DQN) and isinstance(model.policy.q_net.features_extractor, LogOdorExtractor)
    assert [m.out_features for m in model.policy.q_net.q_net if isinstance(m, torch.nn.Linear)] == [64, 64, 3]
    assert any(isinstance(m, torch.nn.Tanh) for m in model.policy.q_net.q_net)

    first, second = tmp_path / "a", tmp_path / "b"
    for directory in (first, second):
        directory.mkdir()
        make_run(directory, agent="dqn_mlp", dqn_learning_starts=16, dqn_target_update_interval=16)
        train_run(directory)
        assert read_json(directory / "status.json")["status"] == "completed"
    assert (first / "replay_buffer.pkl").is_file()
    assert read_json(first / "evaluation.json") == read_json(second / "evaluation.json")


def test_log_odor_stage_is_parameter_free_and_saved_with_the_model(tmp_path):
    env = FruitEnv(FruitEnvConfig(seed=3, odor_noise_std=0.02))
    model = build_model(env, TrainingConfig(n_steps=32, batch_size=16))
    extractor = model.policy.features_extractor
    assert isinstance(extractor, LogOdorExtractor) and sum(p.numel() for p in extractor.parameters()) == 0
    readings = np.zeros((2, 42), dtype=np.float32)
    readings[1] = 0.5
    assert np.allclose(extractor(torch.as_tensor(readings)).numpy(), log_odor(readings, extractor.floor), atol=1e-6)
    model.save(str(tmp_path / "model"))
    assert load_model(tmp_path / "model.zip", "ppo_mlp").policy.features_extractor.floor == extractor.floor
    assert list(extractor.floor) == arena_floors(env)


def test_odor_floor_follows_the_arena_and_the_noise():
    assert odor_floor(FruitEnvConfig()) == pytest.approx(np.exp(-0.5 * np.hypot(9.5, 9.5)))   # weakest reading
    assert odor_floor(FruitEnvConfig(arena_width=20, arena_height=20)) < 1e-5
    assert odor_floor(FruitEnvConfig(arena_width=20, arena_height=20, odor_noise_std=0.01)) == 0.01


def test_checkpoints_during_training_and_resume_after_a_crash(tmp_path, monkeypatch):
    make_run(tmp_path, total_timesteps=128, checkpoint_every=64)
    saved = []
    real_save = training._save_checkpoint
    monkeypatch.setattr(training, "_save_checkpoint",
                        lambda model, directory: (saved.append(model.num_timesteps), real_save(model, directory)))
    train_run(tmp_path)
    assert saved[0] == 64 and saved[-1] == 128   # a checkpoint mid-run, then the final model

    # Pretend the run was meant to be longer and crashed after logging one more episode.
    manifest = read_json(tmp_path / "config.json")
    manifest["training"]["total_timesteps"] = 192
    write_json(tmp_path / "config.json", manifest)
    with (tmp_path / "episodes.csv").open("a", newline="", encoding="utf-8") as file:
        file.write("999,9999,-2.0,10,False,False\n")
    train_run(tmp_path, resume=True)
    state = read_json(tmp_path / "status.json")
    assert state["status"] == "completed", state
    assert (state["timesteps"], state["resumed_from"], state["resume_count"]) == (192, 128, 1)
    with (tmp_path / "episodes.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.reader(file))
    assert rows[0] == list(training.EPISODE_FIELDS) and all(row[0] != "episode" for row in rows[1:])
    assert [int(r[0]) for r in rows[1:]] == list(range(1, len(rows)))   # numbering continues
    assert all(int(r[1]) <= 192 for r in rows[1:])                      # the crashed row was dropped


def test_resume_without_checkpoint_fails_clearly(tmp_path):
    make_run(tmp_path)
    train_run(tmp_path, resume=True)
    state = read_json(tmp_path / "status.json")
    assert state["status"] == "failed" and "checkpoint" in state["message"]


def test_planned_runs_tie_the_odor_pair_to_the_seed():
    _, a = plan_run("ppo_mlp", 1, 1000)
    _, b = plan_run("ppo_mlp", 2, 1000)
    assert (a.odor_profile_seed, b.odor_profile_seed) == (1, 2)
    assert not np.allclose(FruitEnv(a).fruit_profile, FruitEnv(b).fruit_profile)
    assert plan_run("ppo_mlp", 2, 1000, environment={"odor_profile_seed": 9})[1].odor_profile_seed == 9


def test_saved_training_settings_load_without_removed_fields():
    assert training_config_from_dict({"seed": 3, "sensory_transform": "log"}) == TrainingConfig(seed=3)
    with pytest.raises(ValueError, match="sensory_transform"):
        training_config_from_dict({"sensory_transform": "linear"})
