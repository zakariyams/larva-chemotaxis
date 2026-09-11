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
ODOR_FLOOR = 1e-6  # Minimum concentration before log; also covers zero-input ablations.
LOG_ODOR_MIN = math.log(ODOR_FLOOR)


def log_odor(observation):
    """NumPy reference of the log transform, for non-torch policies and tests."""
    return np.log(np.clip(np.asarray(observation, dtype=np.float64), ODOR_FLOOR, 1.0))


def features_extractor_kwargs(transform: str) -> dict:
    """SB3 ``policy_kwargs`` entries implementing ``transform``; empty for linear."""
    if transform not in SENSORY_TRANSFORMS:
        raise ValueError(f"Unknown sensory transform {transform!r}; expected one of {SENSORY_TRANSFORMS}.")
    if transform == "linear":
        return {}
    from rl.sensory_torch import LogOdorExtractor
    return {"features_extractor_class": LogOdorExtractor}
