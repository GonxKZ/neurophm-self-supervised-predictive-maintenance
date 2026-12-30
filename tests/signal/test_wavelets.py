"""Scalogram, packets and cleaning: where the energy goes, and that none is lost."""

import numpy as np
import pytest
import pywt
from numpy.typing import NDArray
from scipy import fft

from neurophm.contracts.arrays import Double
from neurophm.signal.definition import PACKETS, SCALOGRAM
from neurophm.signal.wavelets import clean, packet_energies, scalogram, scalogram_frequencies

RATE = 25_600.0


def noise(length: int, *batch: int) -> Double:
    return np.random.default_rng(length).normal(0, 1, (*batch, length))


def tone(hertz: float, length: int, rate: float = RATE) -> Double:
    return np.sin(2 * np.pi * hertz * np.arange(length) / rate + 0.3)


def complete_scalogram(x: Double, rate: float) -> Double:
    """Every coefficient of the Morlet transform at the rate of the record, averaged in the same cells."""
    length = len(x)
    omega = 2 * np.pi * fft.fftfreq(2 * length, 1 / rate)
    spectrum = fft.fft(x, 2 * length)
    rows: list[Double] = []
    for frequency in scalogram_frequencies(rate):
        scale = 6 / (2 * np.pi * frequency)
        wavelet = np.pi**-0.25 * np.exp(-0.5 * (scale * omega - 6) ** 2) * (omega > 0)
        values = np.fft.ifft(spectrum * wavelet * np.sqrt(2 * np.pi * scale * rate))[:length]
        rows.append(np.sqrt((np.abs(values) ** 2).reshape(SCALOGRAM.cells, -1).mean(axis=1)))
    return np.array(rows)


@pytest.mark.parametrize(("length", "rate"), [(2560, 25_600.0), (20_480, 20_480.0), (32_768, 25_600.0)])
@pytest.mark.parametrize("kind", [np.float64, np.float32])
def test_the_fast_scalogram_is_the_complete_one(
    length: int, rate: float, kind: type[np.float64] | type[np.float32]
) -> None:
    """It is not a matter of rounding: the coefficients of a slower rate are other samples of the same curve."""
    x = noise(length) + 5 * tone(rate / 20, length, rate) * (np.arange(length) % (length // 4) < length // 20)
    expected = complete_scalogram(x, rate)
    result = scalogram(x.astype(kind), rate)
    assert result.dtype == kind
    assert result.shape == (64, 256)
    assert np.linalg.norm(result - expected) < 0.005 * np.linalg.norm(expected)


@pytest.mark.parametrize("row", range(0, 64, 7))
def test_a_tone_at_the_centre_of_a_row_of_the_scalogram_stands_out_there(row: int) -> None:
    frequency = float(scalogram_frequencies(RATE)[row])
    values = scalogram(tone(frequency, 32_768), RATE)[:, 64:192]  # the ends of the record are a step for the wavelets
    assert set(values.argmax(axis=0)) == {row}
    # Half of the amplitude times the wavelet at its centre, from the formulas of Torrence and Compo
    scale = 6 / (2 * np.pi * frequency)
    assert values[row].mean() == pytest.approx(np.pi**-0.25 * np.sqrt(2 * np.pi * scale * RATE) / 2, rel=1e-3)


def test_a_shock_falls_in_its_cell_of_the_scalogram() -> None:
    """With the samples at the start of each interval and not in its middle, it would go to the next one."""
    x = np.zeros(20_480)
    x[80 * 100 + 40] = 1
    fastest = scalogram(x, 20_480.0)[-1]
    assert fastest.argmax() == 100
    assert fastest[99] == pytest.approx(fastest[101], rel=0.05)


def test_a_record_that_does_not_fill_the_cells_has_no_scalogram() -> None:
    assert scalogram(noise(5001), RATE).shape == (64, 256)
    with pytest.raises(ValueError, match="200 samples do not fill 256 cells"):
        scalogram(noise(200), RATE)


@pytest.mark.parametrize("node", range(2**PACKETS.level))
def test_a_tone_at_the_centre_of_a_band_goes_to_its_packet(node: int) -> None:
    width = RATE / 2 / 2**PACKETS.level
    energies = packet_energies(tone((node + 0.5) * width, 32_768))
    assert energies.argmax() == node
    assert energies[node] > 0.75 * energies.sum()  # the bands of these wavelets overlap at their edges


@pytest.mark.parametrize("length", [2560, 20_480, 32_768])
@pytest.mark.parametrize(("kind", "tolerance"), [(np.float64, 1e-10), (np.float32, 1e-5)])
def test_the_packets_keep_the_energy(length: int, kind: type[np.float64] | type[np.float32], tolerance: float) -> None:
    x = noise(length)
    energies = packet_energies(x.astype(kind))
    assert energies.dtype == kind
    assert energies.sum() == pytest.approx(np.square(x).sum(), rel=tolerance)


def test_white_noise_is_shared_equally_among_the_packets() -> None:
    energies = packet_energies(noise(2**17))
    np.testing.assert_allclose(energies / energies.sum(), 1 / 8, rtol=0.05)


def test_the_cleaning_is_the_soft_threshold_of_its_definition() -> None:
    """Each record has its own level of noise, which its finest coefficients say."""
    records = noise(4096, 2) * [[1.0], [3.0]] + 4 * np.sin(np.arange(4096) / 9)
    for x, cleaned in zip(records, clean(records), strict=True):
        whole, *details = pywt.wavedec(x, "db8", level=5)
        limit = np.median(np.abs(details[-1])) / 0.6745 * np.sqrt(2 * np.log(4096))
        kept = [pywt.threshold(detail, limit, "soft") for detail in details]
        np.testing.assert_allclose(cleaned, pywt.waverec([whole, *kept], "db8"), atol=1e-12)


def test_the_cleaning_removes_noise_and_leaves_what_stands_out() -> None:
    pulse: NDArray[np.float64] = 20 * np.exp(-0.5 * ((np.arange(8192) - 4000) / 40) ** 2)
    noisy = pulse + noise(8192)
    cleaned = clean(noisy)
    assert np.std(cleaned - pulse) < 0.25 * np.std(noisy - pulse)
    assert clean(noisy.astype(np.float32)).dtype == np.float32
    assert clean(noisy[:5001]).shape == (5001,)
