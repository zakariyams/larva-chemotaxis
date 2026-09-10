import math

import numpy as np

from environment.odor import OdorField


def test_sensor_geometry_and_concentration() -> None:
    field = OdorField(decay=1.0, sensor_offset=0.5)
    position = np.array([2.0, 2.0])
    left, right = field.sensor_positions(position, heading=0.0)

    np.testing.assert_allclose(left, [2.0, 2.5])
    np.testing.assert_allclose(right, [2.0, 1.5])
    assert field.concentration(position, np.array([2.0, 3.0])) == math.exp(-1.0)


def test_noisy_readings_are_seeded_and_bounded() -> None:
    field = OdorField(decay=0.5, sensor_offset=0.2, noise_std=0.1)
    args = (np.array([1.0, 1.0]), 0.3, np.array([3.0, 4.0]))
    first = field.read(*args, np.random.default_rng(7))
    second = field.read(*args, np.random.default_rng(7))

    np.testing.assert_array_equal(first, second)
    assert np.all((0.0 <= first) & (first <= 1.0))

