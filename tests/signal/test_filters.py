"""The band-pass, by its response, and the filter of Hampel, against the same thing written the long way."""

import numpy as np
import pytest
from scipy.signal import butter, sosfreqz

from neurophm.contracts.arrays import Double
from neurophm.signal.filters import band_pass, hampel

RATE = 25_600.0
BAND = (2500.0, 5500.0)


def noise(length: int, *batch: int) -> Double:
    return np.random.default_rng(length).normal(0, 1, (*batch, length))


@pytest.mark.parametrize("hertz", [500.0, 2000.0, 2500.0, 4000.0, 5500.0, 7000.0])
def test_the_response_of_the_band_pass_is_the_square_of_the_filter(hertz: float) -> None:
    """Twice through the filter: at the edges a tone keeps half of its amplitude, and not 0.71."""
    x = np.sin(2 * np.pi * hertz * np.arange(8192) / RATE)
    middle = slice(2048, 2048 + 4096)  # whole periods of all these tones, far from the ends
    turn = np.exp(-2j * np.pi * hertz * np.arange(8192) / RATE)[middle]
    response = (band_pass(x, RATE, BAND)[middle] * turn).mean() / (x[middle] * turn).mean()
    _, once = sosfreqz(butter(4, BAND, btype="bandpass", fs=RATE, output="sos"), [hertz], fs=RATE)
    assert abs(response) == pytest.approx(abs(once[0]) ** 2, abs=1e-6)
    if abs(response) > 1e-3:
        assert np.angle(response) == pytest.approx(0, abs=1e-6)


def test_the_band_pass_does_not_move_a_shock() -> None:
    x = np.zeros(4096)
    x[2000] = 1
    result = band_pass(x, RATE, BAND)
    assert result.argmax() == 2000
    np.testing.assert_allclose(result[2000 - 500 : 2000], result[2000 + 500 : 2000 : -1], atol=1e-9)


def test_a_tone_that_begins_at_zero_loses_nothing_at_the_start() -> None:
    """Before its first sample, the record goes on turned around it, and that is what such a tone would do."""
    x = np.sin(2 * np.pi * 4000 * np.arange(4096) / RATE)
    assert np.abs(band_pass(x, RATE, BAND) - x)[:50].max() < 0.02


def test_the_band_pass_keeps_the_precision_and_admits_short_records() -> None:
    assert band_pass(noise(2560).astype(np.float32), RATE, BAND).dtype == np.float32
    assert band_pass(noise(20), RATE, BAND).shape == (20,)


def one_by_one(x: Double) -> list[float]:
    padded = np.pad(x, 5, mode="reflect")
    cleaned: list[float] = []
    for at, value in enumerate(x.tolist()):
        window = padded[at : at + 11]
        median = float(np.median(window))
        spread = 1.4826 * float(np.median(np.abs(window - median)))
        cleaned.append(median if abs(value - median) > 3 * spread else value)
    return cleaned


@pytest.mark.parametrize("kind", ["noise", "spikes", "steps"])
def test_the_filter_of_hampel_is_the_one_of_its_definition(kind: str) -> None:
    x = noise(700)
    if kind == "spikes":
        x[::50] += 30
    if kind == "steps":
        x = np.round(x)  # with many equal values, some spreads are zero
    np.testing.assert_array_equal(hampel(x), one_by_one(x))


def test_it_only_replaces_a_sample_that_stands_alone() -> None:
    x = np.sin(2 * np.pi * np.arange(400) / 100)
    spike = x.copy()
    spike[130] += 5
    assert np.flatnonzero(hampel(spike) != spike).tolist() == [130]
    wide = x.copy()
    wide[130:137] += 5  # more than half of the window: now it is the signal
    np.testing.assert_array_equal(hampel(wide)[131:136], wide[131:136])
