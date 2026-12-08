"""Report statistics: learning speed, exact permutation tests and label spacing."""
from itertools import pairwise

import numpy as np

from experiments.results import jsonable, permutation_p, sign_flip_p, spread_labels, steps_to_threshold


def test_steps_to_threshold_uses_the_rolling_window():
    steps = np.arange(1, 11) * 100
    fruit = np.array([0, 0, 0, 1, 1, 1, 1, 0, 1, 1], dtype=float)
    assert steps_to_threshold(steps, fruit, threshold=0.75, window=4) == 600   # episodes 3-6: 3 of 4
    assert steps_to_threshold(steps, fruit, threshold=1.0, window=5) is None
    assert steps_to_threshold(steps[:3], fruit[:3], threshold=0.1, window=4) is None   # too few episodes


def test_permutation_tests_are_exact():
    # 5 vs 5 fully separated: 2 of the 252 splits are as extreme (both directions).
    assert np.isclose(permutation_p([0.9] * 5, [0.1] * 5), 2 / 252)
    assert permutation_p([0.5, 0.6], [0.5, 0.6]) == 1.0
    # Paired over 5 seeds, all differences positive: only the all-plus and all-minus sign patterns match.
    p, seeds = sign_flip_p({s: 0.9 for s in range(5)}, {s: 0.2 for s in range(5)})
    assert seeds == 5 and np.isclose(p, 2 / 32)
    assert sign_flip_p({1: 0.5}, {2: 0.5}) is None   # no shared seeds to pair


def test_end_labels_never_overlap_and_json_has_no_nan():
    placed = spread_labels([(0.05, 300), (0.06, 300), (0.9, 300)], gap=0.04)
    ys = [y for _, y, _ in placed]
    assert all(b - a >= 0.04 - 1e-12 for a, b in pairwise(ys))
    assert [v for v, _, _ in placed] == [0.05, 0.06, 0.9]   # labels keep their true values
    assert jsonable({"a": (0.5, float("nan")), 3: [float("nan")]}) == {"a": [0.5, None], "3": [None]}
