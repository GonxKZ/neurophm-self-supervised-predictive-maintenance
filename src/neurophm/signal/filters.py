"""Filters in time: a band-pass that delays nothing, and the one of Hampel, which replaces the samples out of place."""

import math

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import butter, sosfiltfilt

from neurophm.signal.definition import BAND_PASS, HAMPEL, Band, BandPass, Hampel
from neurophm.signal.transforms import Real


def band_pass(x: Real, rate_hz: float, band: Band, by: BandPass = BAND_PASS) -> Real:
    """The record between two frequencies. It goes through the filter forwards and backwards, so nothing is delayed.

    That looks ahead, which is only possible in a record that has already ended.
    """
    low, high = band
    sections = butter(by.order, (low, high), btype="bandpass", fs=rate_hz, output="sos")
    edge = min(math.ceil(by.edge * rate_hz / (high - low)), x.shape[-1] - 1)
    return sosfiltfilt(sections, x, axis=-1, padtype="odd", padlen=edge).astype(x.dtype)


def hampel(x: Real, by: Hampel = HAMPEL) -> Real:
    """The record with the samples that stand far from their neighbours replaced by the median of these.

    Far is more than `threshold` standard deviations of the window. It is only here to be compared: see
    `docs/senal.md`.
    """
    half = by.length // 2
    padded = np.pad(x, [(0, 0)] * (x.ndim - 1) + [(half, half)], mode="reflect")
    window = np.sort(sliding_window_view(padded, by.length, axis=-1), axis=-1)
    median = window[..., half]
    # In a sorted window the nearest half is a run that holds the median, and its farthest end is the median distance
    spread = np.full_like(median, np.inf)
    for first in range(half + 1):
        farthest = np.maximum(median - window[..., first], window[..., first + half] - median)
        np.minimum(spread, farthest, out=spread)
    return np.where(np.abs(x - median) > by.threshold * (by.gaussian * spread), median, x)
