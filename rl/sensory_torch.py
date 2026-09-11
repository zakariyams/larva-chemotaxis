"""Torch implementation of the fixed log-odor sensory stage (see rl/sensory.py).

Defined at module level so SB3 checkpoints reference it by import path and
``PPO.load`` restores it without extra files. Graph policies should reuse this
extractor so every architecture sees identical sensory input.
"""
import torch
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from rl.sensory import ODOR_FLOOR


class LogOdorExtractor(BaseFeaturesExtractor):
    """Parameter-free ``log(clip(odor, 1e-6, 1))``; output size equals input size."""

    def __init__(self, observation_space):
        super().__init__(observation_space, features_dim=int(observation_space.shape[0]))

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return torch.log(observations.clamp(ODOR_FLOOR, 1.0))
