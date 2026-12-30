"""Transforms with wavelets: the scalogram, the energy of the packets and the cleaning by thresholds."""

import math
from functools import lru_cache
from typing import NamedTuple, cast

import numpy as np
import pywt
from numpy.typing import NDArray
from scipy import fft

from neurophm.contracts.arrays import Double
from neurophm.signal.definition import CLEANING, PACKETS, SCALOGRAM, Cleaning, Packets, Scalogram
from neurophm.signal.transforms import Real, power_of, smooth


class _Row(NamedTuple):
    """How to compute one frequency of the scalogram from the spectrum of the record."""

    first: int  # the wavelet covers the bins [first, first + len(weights))
    per_cell: int  # samples averaged in each cell
    weights: NDArray[np.complex128]


def scalogram_frequencies(rate_hz: float, by: Scalogram = SCALOGRAM) -> Double:
    return rate_hz * np.geomspace(by.lowest, by.highest, by.frequencies)


def scalogram(x: Real, rate_hz: float, by: Scalogram = SCALOGRAM) -> Real:
    """[..., frequencies, cells] Effective value of the Morlet transform in each cell of time.

    A wavelet only covers part of the spectrum, so each frequency is computed at the rate that its part needs and not at
    that of the record. The end of the record that does not fill the cells is dropped.
    """
    length = x.shape[-1] // by.cells * by.cells
    if not length:
        raise ValueError(f"{x.shape[-1]} samples do not fill {by.cells} cells")
    spectrum = fft.rfft(x[..., :length], n=2 * length, axis=-1)  # with zeros behind, the end does not touch the start
    rows: list[Real] = []
    for row in _rows(length, rate_hz, by):  # all at once would need twenty times the memory
        part = spectrum[..., row.first : row.first + len(row.weights)] * row.weights.astype(spectrum.dtype)
        samples = by.cells * row.per_cell
        z = fft.ifft(part, n=2 * samples, axis=-1, norm="forward")[..., :samples]
        rows.append(power_of(z).reshape(*x.shape[:-1], by.cells, row.per_cell).mean(axis=-1))
    return np.sqrt(np.stack(rows, axis=-2))


@lru_cache(maxsize=16)
def _rows(length: int, rate_hz: float, by: Scalogram) -> tuple[_Row, ...]:
    """Torrence and Compo (1998), with each band moved to the origin, which does not change the modulus."""
    size = 2 * length
    rows: list[_Row] = []
    for frequency in scalogram_frequencies(rate_hz, by).tolist():
        scale = by.omega / (2 * math.pi * frequency)
        per_bin = 2 * math.pi * rate_hz / size * scale  # radians
        first = max(0, math.ceil((by.omega - by.reach) / per_bin))
        last = min(length, math.floor((by.omega + by.reach) / per_bin) + 1)
        per_cell = smooth(max(by.least_samples, -(-(last - first) // (2 * by.cells))))
        bins = np.arange(first, last)
        wavelet = np.pi**-0.25 * np.exp(-0.5 * (per_bin * bins - by.omega) ** 2)
        # The samples of the slower rate stay in the middle of the time that each one stands for, not at its beginning
        delay = (size / (2 * by.cells * per_cell) - 1) / 2
        weights = math.sqrt(2 * math.pi * scale * rate_hz) * wavelet * np.exp(2j * np.pi * bins * delay / size) / size
        rows.append(_Row(first, per_cell, weights))
    return tuple(rows)


def packet_energies(x: Real, by: Packets = PACKETS) -> Real:
    """[..., nodes] Energy in each of the equal bands that share the spectrum, from low to high.

    With the record taken as periodic, the nodes add up to its energy. The end that has no pair is dropped.
    """
    nodes = 2**by.level
    whole = x[..., : x.shape[-1] // nodes * nodes]
    tree = pywt.WaveletPacket(whole, by.wavelet, mode="periodization", maxlevel=by.level, axis=-1)
    bands = cast("list[pywt.WaveletPacket]", tree.get_level(by.level, order="freq"))
    return np.stack([np.square(cast("Real", band.data)).sum(axis=-1) for band in bands], axis=-1)


def clean(x: Real, by: Cleaning = CLEANING) -> Real:
    """Removes what the universal threshold of Donoho and Johnstone takes for noise.

    It also removes more than half of the line of a fault that is starting, so nothing in the package uses it:
    `docs/senal.md` compares the two.
    """
    whole, *details = cast("list[Real]", pywt.wavedec(x, by.wavelet, mode="symmetric", level=by.level, axis=-1))
    noise = np.median(np.abs(details[-1]), axis=-1, keepdims=True) / by.gaussian
    limit = noise * math.sqrt(2 * math.log(x.shape[-1]))
    kept = [np.sign(detail) * np.maximum(np.abs(detail) - limit, 0) for detail in details]
    return cast("Real", pywt.waverec([whole, *kept], by.wavelet, mode="symmetric", axis=-1))[..., : x.shape[-1]]
