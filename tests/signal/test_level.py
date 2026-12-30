"""The level of vibration of one record."""

from statistics import pstdev

import numpy as np

from neurophm.contracts.signals import Signal
from neurophm.signal.level import rms


def test_the_level_of_a_sine_is_its_amplitude_over_the_square_root_of_two_whatever_its_mean() -> None:
    phase = 2 * np.pi * 50 * np.arange(2560) / 25_600  # five whole turns
    samples = np.stack([2 * np.sin(phase), 0.01 * np.sin(phase) + 100, np.zeros(2560)]).astype(np.float32)
    level = rms(Signal(samples, 25_600.0, ("x", "y", "z")))
    np.testing.assert_allclose(level, [2 / np.sqrt(2), 0.01 / np.sqrt(2), 0], rtol=1e-3)
    assert level.dtype == np.float64


def test_the_level_is_computed_in_double_precision() -> None:
    samples = np.random.default_rng(0).normal(500, 0.02, (1, 4000)).astype(np.float32)
    level = rms(Signal(samples, 25_600.0, ("x",)))
    np.testing.assert_allclose(level[0], pstdev(samples[0].tolist()), rtol=1e-9)
