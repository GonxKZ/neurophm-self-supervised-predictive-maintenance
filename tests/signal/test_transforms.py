"""Spectra, density and envelope: against SciPy, which computes them in another way, and against what physics says."""

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy import fft
from scipy import signal as reference

from neurophm.contracts.arrays import Double
from neurophm.signal.definition import WELCH
from neurophm.signal.transforms import (
    envelope_spectrum,
    smooth,
    spectral_kurtosis,
    spectrum,
    stft_power,
    welch,
)

RATE = 25_600.0
LENGTHS = (2560, 20_480, 32_768, 5001)  # FEMTO, IMS, XJTU-SY and an odd one
PRECISIONS = [pytest.param(np.float64, 1e-12, id="double"), pytest.param(np.float32, 1e-6, id="single")]
type Kind = type[np.float64] | type[np.float32]


def noise(length: int, *batch: int) -> Double:
    return np.random.default_rng(length).normal(0, 1, (*batch, length))


def error(value: NDArray[np.floating], expected: Double) -> float:
    return float(np.linalg.norm(value - expected) / np.linalg.norm(expected))


def strikes(frequency: float, seconds: float = 1.28, resonance: float = 4000.0) -> Double:
    """A structure that rings for a moment `frequency` times a second."""
    time = np.arange(round(seconds * RATE)) / RATE
    since = np.mod(time, 1 / frequency)
    return np.exp(-1000 * since) * np.sin(2 * np.pi * resonance * since)


def height(values: NDArray[np.floating], step_hz: float, hertz: float) -> float:
    """The highest value at that frequency, give or take one step."""
    at = round(hertz / step_hz)
    return float(values[at - 1 : at + 2].max())


@pytest.mark.parametrize("length", LENGTHS)
@pytest.mark.parametrize(("kind", "tolerance"), PRECISIONS)
class TestAgainstScipy:
    def test_spectrum(self, length: int, kind: Kind, tolerance: float) -> None:
        x = noise(length) + 5
        window = reference.windows.hann(length, sym=False)
        expected = 4 / length * np.abs(fft.rfft((x - x.mean()) * window))
        result = spectrum((x - x.mean()).astype(kind), RATE, 2000)
        assert result.dtype == kind
        assert len(result) == int(np.ceil(2000 * length / RATE)) + 1
        assert error(result, expected[: len(result)]) < tolerance

    @pytest.mark.parametrize("band", [(0.0, 12_800.0), (0.0, float("inf")), (500.0, 2500.0), (5500.0, 10_000.0)])
    def test_envelope_spectrum(self, length: int, kind: Kind, tolerance: float, band: tuple[float, float]) -> None:
        x = noise(length)
        x -= x.mean()
        bins = fft.rfft(x)
        hertz = fft.rfftfreq(length, 1 / RATE)
        bins[(hertz < band[0]) | (hertz >= min(band[1], RATE / 2))] = 0
        squared = np.abs(np.asarray(reference.hilbert(fft.irfft(bins, length)))) ** 2
        window = reference.windows.hann(length, sym=False)
        expected = 4 / length * np.abs(fft.rfft((squared - squared.mean()) * window))
        result = envelope_spectrum(x.astype(kind), RATE, band, 1500)
        assert result.dtype == kind
        assert error(result, expected[: len(result)]) < tolerance

    def test_welch(self, length: int, kind: Kind, tolerance: float) -> None:
        x = noise(length) + 5
        size = WELCH.short_length if length <= 2560 else WELCH.length
        _, expected = reference.welch(x, RATE, window="hann", nperseg=size, detrend="constant")
        result = welch(x.astype(kind), RATE)
        assert result.dtype == kind
        assert error(result, expected) < tolerance

    def test_stft(self, length: int, kind: Kind, tolerance: float) -> None:
        x = noise(length)
        window = reference.windows.hann(256, sym=False)
        _, _, values = reference.stft(
            x, window=window, nperseg=256, noverlap=192, boundary=None, padded=False, scaling="spectrum"
        )
        expected = np.abs(values.T * window.sum()) ** 2
        result = stft_power(x.astype(kind))
        assert result.dtype == kind
        assert result.shape == ((length - 256) // 64 + 1, 129)
        assert error(result, expected) < tolerance


@pytest.mark.parametrize("length", [1, 2, 7, 11, 13, 1000, 5001, 32_768])
def test_a_smooth_length_is_the_first_one_that_is_enough(length: int) -> None:
    products = {2**a * 3**b * 5**c for a in range(17) for b in range(11) for c in range(8)}
    assert smooth(length) == min(product for product in products if product >= length)


def test_the_spectrum_measures_the_amplitude_of_a_tone_also_between_two_bins() -> None:
    time = np.arange(32_768) / RATE
    for hertz in (100.0, 100.3):
        fine = spectrum(0.7 * np.sin(2 * np.pi * hertz * time), RATE, 500, finer=4)
        step = RATE / 32_768 / 4
        assert fine.max() == pytest.approx(0.7, rel=0.01)
        assert np.argmax(fine) * step == pytest.approx(hertz, abs=step)


def test_the_envelope_shows_the_strikes_and_their_multiples() -> None:
    step = RATE / 32_768
    for band in ((0.0, float("inf")), (2500.0, 5500.0)):
        lines = envelope_spectrum(strikes(107.9), RATE, band, 1000)
        for multiple in (1, 2, 3):
            assert height(lines, step, 107.9 * multiple) > 100 * height(lines, step, 107.9 * (multiple + 0.5))


def test_the_spectrum_of_the_record_does_not_show_them() -> None:
    """That is what the envelope is for: the strikes excite the resonance, and the record hardly moves at their rate."""
    step = RATE / 32_768
    record = spectrum(strikes(107.9), RATE, 6000)
    envelope = envelope_spectrum(strikes(107.9), RATE, (0.0, 12_800.0), 6000)
    assert record.argmax() * step == pytest.approx(4000, abs=107.9)
    assert height(record, step, 107.9) < 0.1 * record.max()
    assert envelope.argmax() * step == pytest.approx(107.9, abs=step)


def test_a_tone_that_changes_slowly_gives_the_line_of_its_changes() -> None:
    """(1 + m cos)^2 = 1 + m^2 / 2 + 2 m cos + m^2 / 2 cos(2 ...), whatever the frequency of the tone."""
    time = np.arange(25_600) / RATE
    x = (1 + 0.3 * np.cos(2 * np.pi * 40 * time)) * np.sin(2 * np.pi * 3000 * time)
    lines = envelope_spectrum(x, RATE, (2500.0, 5500.0), 200)
    assert lines[40] == pytest.approx(0.6, rel=1e-9)
    assert lines[80] == pytest.approx(0.045, rel=1e-9)
    assert lines[120] < 1e-12


def test_a_band_outside_the_record_is_an_error() -> None:
    with pytest.raises(ValueError, match="nothing between 11000 and 12000 Hz"):
        envelope_spectrum(noise(2048), 20_480.0, (11_000.0, 12_000.0), 100)


def test_the_density_adds_up_to_the_power() -> None:
    x = noise(32_768)
    assert welch(x, RATE).sum() * RATE / 1024 == pytest.approx(x.var(), rel=0.02)


def test_the_stft_keeps_the_energy() -> None:
    """The squares of four Hann windows that overlap add up to 1.5 wherever the four are there."""
    x = noise(8192)
    x[:256] = x[-256:] = 0
    power = stft_power(x)
    both_sides = power[:, 0] + 2 * power[:, 1:-1].sum(axis=1) + power[:, -1]
    assert both_sides.sum() / 256 == pytest.approx(1.5 * np.square(x).sum(), rel=1e-12)


def test_the_spectral_kurtosis_tells_noise_from_a_tone_and_from_shocks() -> None:
    background = noise(32_768)
    time = np.arange(32_768) / RATE
    assert abs(np.median(spectral_kurtosis(background))) < 0.1
    tone = background * 1e-3 + np.sin(2 * np.pi * 3000 * time)
    assert spectral_kurtosis(tone)[28] == pytest.approx(-1, abs=0.01)  # the first value is that of the bin 2
    shocks = background * 0.05 + strikes(20.0)
    assert spectral_kurtosis(shocks)[38] > 3
