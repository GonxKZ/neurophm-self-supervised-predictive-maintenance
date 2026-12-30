"""Many records at once give what each one gives alone, with any shape in front of the time."""

from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest

from neurophm.signal.definition import ENTROPY
from neurophm.signal.entropy import multiscale_entropy
from neurophm.signal.filters import band_pass, hampel
from neurophm.signal.lines import stand_out
from neurophm.signal.transforms import Real, envelope_spectrum, spectral_kurtosis, spectrum, stft_power, welch
from neurophm.signal.wavelets import clean, packet_energies, scalogram

RATE = 25_600.0
BAND = (2500.0, 5500.0)
TRANSFORMS: dict[str, Callable[[Real], Real]] = {
    "spectrum": lambda x: spectrum(x, RATE, 2000, finer=4),
    "envelope_spectrum": lambda x: envelope_spectrum(x, RATE, BAND, 1000, finer=4),
    "welch": lambda x: welch(x, RATE),
    "stft_power": stft_power,
    "spectral_kurtosis": spectral_kurtosis,
    "scalogram": lambda x: scalogram(x, RATE),
    "packet_energies": packet_energies,
    "clean": clean,
    "band_pass": lambda x: band_pass(x, RATE, BAND),
    "hampel": hampel,
    "stand_out": lambda x: stand_out(np.abs(x), 32),
    "multiscale_entropy": lambda x: multiscale_entropy(x, replace(ENTROPY, samples=512)),  # the whole one is slow
}


@pytest.mark.parametrize("name", TRANSFORMS)
@pytest.mark.parametrize(("kind", "tolerance"), [(np.float64, 1e-12), (np.float32, 1e-6)], ids=["double", "single"])
def test_thirty_two_records_together_are_those_records_one_by_one(
    name: str, kind: type[np.float64] | type[np.float32], tolerance: float
) -> None:
    """A library may use other instructions for a batch, so the last digit is allowed to change."""
    transform = TRANSFORMS[name]
    x = np.random.default_rng(0).normal(0, 1, (32, 5120)).astype(kind)
    x[:, ::700] *= 30
    x *= np.arange(1, 33, dtype=kind)[:, None]
    together, alone = transform(x), np.stack([transform(row) for row in x])
    assert together.shape == alone.shape
    assert together.dtype == alone.dtype
    apart = np.linalg.norm((together - alone).reshape(32, -1), axis=1)
    assert (apart <= tolerance * np.linalg.norm(alone.reshape(32, -1), axis=1)).all()
    np.testing.assert_array_equal(transform(x.reshape(4, 8, -1)), together.reshape(4, 8, *together.shape[1:]))


@pytest.mark.parametrize("name", TRANSFORMS)
def test_a_transform_never_writes_on_its_input(name: str) -> None:
    x = np.random.default_rng(1).normal(0, 1, (2, 5120))
    before = x.copy()
    x.flags.writeable = False
    TRANSFORMS[name](x)
    np.testing.assert_array_equal(x, before)
