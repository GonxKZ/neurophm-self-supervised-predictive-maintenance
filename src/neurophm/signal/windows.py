"""From a whole record to the windows of 0.1 s that the networks read."""

from dataclasses import replace
from fractions import Fraction

import numpy as np
from scipy.signal import firwin, resample_poly

from neurophm.contracts.arrays import Single
from neurophm.contracts.signals import Signal
from neurophm.signal.definition import WINDOWS


def resample(signal: Signal, rate_hz: float) -> Signal:
    """The same record at another rate, without the frequencies that do not fit in it."""
    ratio = Fraction(rate_hz / signal.rate_hz).limit_denominator(WINDOWS.terms)
    samples = signal.samples
    if ratio != 1:
        up, down = ratio.numerator, ratio.denominator
        slowest = max(up, down)
        taps = firwin(2 * WINDOWS.crossings * slowest + 1, 1 / slowest, window=("kaiser", WINDOWS.beta))
        # With "mean" the filter works around the mean of each channel and does not ring at the ends of the record
        whole = resample_poly(samples.astype(np.float64), up, down, axis=1, window=taps, padtype="mean")
        samples = whole.astype(np.float32)
    return replace(signal, samples=samples, rate_hz=rate_hz)


def windows(signal: Signal, length: int = WINDOWS.length) -> Single:
    """[channels, windows, length] at 25 600 Hz, each window divided by its own RMS.

    The end of the record that does not fill a window is dropped. A window of a flat channel is NaN.
    """
    centred = signal.samples - signal.samples.mean(axis=1, keepdims=True, dtype=np.float64)
    even = resample(replace(signal, samples=centred.astype(np.float32)), WINDOWS.rate_hz).samples
    count = even.shape[1] // length
    cut = even[:, : count * length].reshape(len(even), count, length)
    level = np.sqrt(np.square(cut, dtype=np.float64).mean(axis=2, keepdims=True))
    return np.divide(cut, level, out=np.full(cut.shape, np.nan, dtype=np.float32), where=level > 0)
