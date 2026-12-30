"""The other input that the encoder is tried with: the spectrum of the envelope of a whole record, in turns."""

import numpy as np

from neurophm.contracts.arrays import Single
from neurophm.contracts.signals import Signal
from neurophm.signal.definition import ORDER_SPECTRUM, OrderSpectrum
from neurophm.signal.lines import read_lines
from neurophm.signal.quality import standard
from neurophm.signal.transforms import envelope_spectrum


def order_spectrum(signal: Signal, length: int = 2560, by: OrderSpectrum = ORDER_SPECTRUM) -> Single:
    """[channels, 1, length] From 0 to 64 times per turn: an alternative to `windows`.

    A fault is always in the same cells, whatever the speed. Each channel is divided by its effective value, so nothing
    says how strong the vibration was. A channel that is flat, or that has something that is not a number, is NaN.
    """
    if signal.speed_hz is None:
        raise ValueError("the orders need the speed of the shaft, and this record does not have it")
    result = np.full((len(signal.channels), 1, length), np.nan, dtype=np.float32)
    x, alive = standard(signal)
    if not alive.any():
        return result
    reading = read_lines(x, signal.rate_hz, signal.speed_hz)
    speed = signal.speed_hz if reading is None or reading.speed_hz is None else reading.speed_hz
    amplitude = envelope_spectrum(x, signal.rate_hz, by.band, by.highest * speed, finer=by.finer)
    # Each value of the spectrum stands for the stretch around it, so a cell can be narrower or wider than that
    energy = np.zeros((len(amplitude), amplitude.shape[-1] + 1))  # up to each value of the spectrum
    np.square(amplitude, dtype=np.float64).cumsum(axis=-1, out=energy[:, 1:])
    turns = (np.arange(energy.shape[-1], dtype=np.float64) - 0.5) / (by.finer * signal.seconds * speed)
    edges = np.linspace(0, by.highest, length + 1)
    cells = np.sqrt([np.maximum(np.diff(np.interp(edges, turns, row)), 0) for row in energy])
    result[alive, 0] = cells / np.sqrt(np.square(cells).mean(axis=-1, keepdims=True))
    return result
