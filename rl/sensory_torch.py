"""Torch implementation of the fixed log-odor sensory stage (see rl/sensory.py).

Defined at module level so SB3 checkpoints reference it by import path and
``PPO.load`` restores it without extra files. Graph policies should reuse this
extractor so every architecture sees identical sensory input.
"""
import torch
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from rl.sensory import ODOR_FLOOR


class LogOdorExtractor(BaseFeaturesExtractor):
    """Parameter-free ``log(clip(odor, floor, 1))``; output size equals input size.

    ``floor`` is fixed per run from the arena (``rl.sensory.odor_floor``) and saved
    with the checkpoint; older checkpoints without it keep ``ODOR_FLOOR``.
    """

    def __init__(self, observation_space, floor: float = ODOR_FLOOR):
        super().__init__(observation_space, features_dim=int(observation_space.shape[0]))
        self.floor = float(floor)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return torch.log(observations.clamp(self.floor, 1.0))
