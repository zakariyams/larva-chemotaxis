"""Fixed sensory transduction shared by every policy architecture.

The environment emits bilateral odor concentrations in [0, 1]. Far from the
source both readings are tiny and their left/right difference shrinks
exponentially with distance, which an unnormalized network rarely learns to
use. Taking the logarithm makes the bilateral contrast independent of distance
(``log L - log R`` depends only on bearing), similar to the roughly logarithmic
concentration coding of olfactory receptor neurons.

This stage has no trainable parameters and sits *before* any network. The MLP
baseline, the biological connectome policy and its degree-preserving random
control must all receive the same transformed input, delivered to their
sensory (ORN) input nodes, so the transform never favors one topology.
"""
from __future__ import annotations

import math

import numpy as np

SENSORY_TRANSFORMS = ("log", "linear")
# Floor used by checkpoints saved before the floor followed the arena, and when no
# arena is known. New runs use ``odor_floor(arena)`` instead.
ODOR_FLOOR = 1e-3
LOG_ODOR_MIN = math.log(ODOR_FLOOR)


def odor_floor(config) -> float:
    """Smallest odor reading that still carries information in this arena.

    Readings are clipped to this floor before the log. It is the larger of:

    * the weakest real reading, at the farthest possible fruit distance
      (about 1.2e-3 on the default 10x10 arena, 1e-6 on 20x20). Lower floors add
      nothing, and noise-free arenas never reach this one;
    * the noise level. Noise can clip a reading to exactly 0, and a reading below
      the noise is indistinguishable from it. Without this, a 1e-6 floor turned
      those zeros into -13.8 spikes against a normal range of about -5..0.
    """
    farthest = math.hypot(config.arena_width - config.fruit_radius, config.arena_height - config.fruit_radius)
    return min(1.0, max(math.exp(-config.odor_decay * farthest), config.odor_noise_std))


def log_odor(observation, floor: float = ODOR_FLOOR):
    """NumPy reference of the log transform, for non-torch policies and tests."""
    return np.log(np.clip(np.asarray(observation, dtype=np.float64), floor, 1.0))


def features_extractor_kwargs(transform: str, floor: float = ODOR_FLOOR) -> dict:
    """SB3 ``policy_kwargs`` entries implementing ``transform``; empty for linear."""
    if transform not in SENSORY_TRANSFORMS:
        raise ValueError(f"Unknown sensory transform {transform!r}; expected one of {SENSORY_TRANSFORMS}.")
    if transform == "linear":
        return {}
    from rl.sensory_torch import LogOdorExtractor
    return {"features_extractor_class": LogOdorExtractor, "features_extractor_kwargs": {"floor": float(floor)}}


def arena_floor(env) -> float:
    """``odor_floor`` of the FruitEnv inside ``env`` (wrappers allowed); ODOR_FLOOR if none."""
    config = getattr(getattr(env, "unwrapped", env), "config", None)
    return odor_floor(config) if config is not None else ODOR_FLOOR
