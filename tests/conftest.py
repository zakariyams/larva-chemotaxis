"""Shared test helpers: tiny training runs and the connectome-data skip marker."""
from dataclasses import asdict

import pytest

from connectome.berck2016 import DATA_DIR, FILES
from environment import FruitEnvConfig
from rl.config import TrainingConfig
from rl.storage import write_json

needs_connectome_data = pytest.mark.skipif(
    not all((DATA_DIR / name).is_file() for name in FILES.values()),
    reason="Needs eLife 14859 supplementary files 1 and 2 in data/raw/berck2016/",
)


def make_run(directory, **training) -> TrainingConfig:
    """Write a queued run with a tiny budget and 10-step episodes into ``directory``."""
    settings = TrainingConfig(**{"total_timesteps": 64, "n_steps": 32, "batch_size": 16, "n_epochs": 1,
                                 "evaluation_episodes": 3, "seed": 7, **training})
    write_json(directory / "config.json", {"agent": settings.agent, "training": asdict(settings),
                                           "environment": asdict(FruitEnvConfig(max_steps=10))})
    write_json(directory / "status.json", {"status": "queued"})
    return settings
