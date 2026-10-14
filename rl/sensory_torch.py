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

    ``floor`` is fixed per run from the arena (``rl.sensory.arena_floor``) and saved
    with the checkpoint; older checkpoints without it keep ``ODOR_FLOOR``. It is one
    value, or one per input for receptor channels (``rl.sensory.channel_floors``).
    The floor is a plain attribute, not a buffer, so older state dicts still load.
    """

    def __init__(self, observation_space, floor=ODOR_FLOOR):
        super().__init__(observation_space, features_dim=int(observation_space.shape[0]))
        self.floor = float(floor) if isinstance(floor, (int, float)) else tuple(float(f) for f in floor)
        if isinstance(self.floor, tuple) and len(self.floor) != self.features_dim:
            raise ValueError(f"{len(self.floor)} floors for {self.features_dim} inputs.")

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        if isinstance(self.floor, float):
            return torch.log(observations.clamp(self.floor, 1.0))
        floor = torch.as_tensor(self.floor, dtype=observations.dtype, device=observations.device)
        return torch.log(torch.maximum(observations.clamp(max=1.0), floor))
