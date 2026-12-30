"""The transforms of a whole record: spectra, power density and envelope.

The last axis is time and the others are a batch. The result has the precision of the input.
"""

import math
from functools import lru_cache

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray
from scipy import fft  # with batches in single precision, several times faster than numpy.fft

from neurophm.contracts.arrays import Double
from neurophm.signal.definition import STFT, WELCH, Band, Stft, Welch

type Real = NDArray[np.floating]  # single or double precision
type Complex = NDArray[np.complexfloating]


def smooth(least: int) -> int:
    """The first length from `least` on with no factor but 2, 3 and 5, which is what an FFT computes fast.

    SciPy also takes 7 and 11, and other libraries do not. A length that a library chose would change the results.
    """
    length = max(least, 1)
    while _rest(length) > 1:
        length += 1
    return length


def _rest(length: int) -> int:
    for factor in (2, 3, 5):
        while length % factor == 0:
            length //= factor
    return length


@lru_cache(maxsize=16)
def hann(length: int) -> Double:
    """Periodic: the sample that would repeat the first one is left out."""
    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(length) / length)
    window.flags.writeable = False  # everyone gets the same array
    return window


def power_of(z: Complex) -> Real:
    return z.real**2 + z.imag**2


def spectrum(x: Real, rate_hz: float, up_to_hz: float, *, finer: int = 1) -> Real:
    """[..., frequencies] Amplitude of each frequency, without the mean: a sine of amplitude 1 has a peak of height 1.

    They go from 0 to `up_to_hz` in steps of 1 / (finer x seconds of the record), through a Hann window.
    """
    samples = x.shape[-1]
    count = _count(samples, rate_hz, up_to_hz)
    return _amplitude(fft.rfft(x, axis=-1)[..., :count] / samples, count, finer)


def envelope_spectrum(x: Real, rate_hz: float, band: Band, up_to_hz: float, *, finer: int = 1) -> Real:
    """[..., frequencies] The spectrum, as in `spectrum`, of the squared envelope of what the record has in a band.

    Shocks that repeat f times a second make the structure ring at some high frequency. The spectrum of the record only
    shows that ringing. The one of the envelope, which is how loud the ringing is at each moment, has a line at f.
    """
    samples = x.shape[-1]
    low, high = band
    first = math.ceil(low * samples / rate_hz)
    last = min(math.ceil(min(high, rate_hz) * samples / rate_hz), (samples + 1) // 2)
    if first >= last:
        raise ValueError(f"nothing between {low:g} and {high:g} Hz in a record at {rate_hz:g} Hz")
    # Moving the band to the origin does not change the modulus, and twice its width is enough for the square
    length = smooth(2 * (last - first))
    analytic = fft.ifft(fft.rfft(x, axis=-1)[..., first:last], n=length, axis=-1, norm="forward") * (2 / samples)
    count = _count(samples, rate_hz, up_to_hz)
    return _amplitude(fft.rfft(power_of(analytic), axis=-1, norm="forward")[..., :count], count, finer)


def _count(samples: int, rate_hz: float, up_to_hz: float) -> int:
    """Bins up to that frequency. The window mixes each one with its neighbours, so there is another one behind."""
    return math.ceil(up_to_hz * samples / rate_hz) + 2


def _amplitude(bins: Complex, count: int, finer: int) -> Real:
    """From the Fourier coefficients of a signal to its spectrum through a Hann window, with zeros behind."""
    length = smooth(2 * count)
    bins[..., 0] = 0  # the mean
    slow = fft.irfft(bins, n=length, axis=-1, norm="forward")
    padded = fft.rfft(slow * hann(length).astype(slow.dtype), n=finer * length, axis=-1)
    return np.abs(padded[..., : (count - 2) * finer + 1]) * (4 / length)


def welch(x: Real, rate_hz: float, by: Welch = WELCH) -> Real:
    """[..., frequencies] Power per hertz, from 0 to half the rate."""
    length = by.length if x.shape[-1] > by.short_record else by.short_length
    window = hann(length).astype(x.dtype)
    frames = sliding_window_view(x, length, axis=-1)[..., :: length // 2, :]
    frames = (frames - frames.mean(axis=-1, keepdims=True)) * window
    power = power_of(fft.rfft(frames, axis=-1)).mean(axis=-2)
    power[..., 1:-1] *= 2  # the negative frequencies, which the two ends do not have
    return power / (rate_hz * float(np.square(window).sum()))


def stft_power(x: Real, by: Stft = STFT) -> Real:
    """[..., windows, frequencies] Squared modulus of the transform of each whole window, without any scale."""
    frames = sliding_window_view(x, by.length, axis=-1)[..., :: by.hop, :]
    return power_of(fft.rfft(frames * hann(by.length).astype(x.dtype), axis=-1))


def spectral_kurtosis(x: Real, by: Stft = STFT) -> Real:
    """[..., frequencies] How uneven the power of each frequency is in time: 0 in noise, -1 in a tone, more in shocks.

    A frequency that is not in the signal is as even as a tone. The ends of the spectrum are left out: the transform of
    noise is real there, and its value is another.
    """
    power = stft_power(x, by)[..., 2:-2]
    level = np.square(power.mean(axis=-2))
    return np.divide(np.square(power).mean(axis=-2), level, out=np.ones_like(level), where=level > 0) - 2
