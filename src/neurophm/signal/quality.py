"""What can be wrong with a record. The checks only say it: nothing here corrects a signal."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import median_filter

from neurophm.contracts.arrays import Flags, Single
from neurophm.contracts.signals import Issue, Quality, Signal
from neurophm.signal.definition import CHECKS


def check(signal: Signal) -> Quality:
    """What is wrong in any of its channels. After any of the first three, the record is of no use."""
    x, alive = standard(signal)
    finite = np.isfinite(signal.samples).all(axis=1)
    found: dict[Issue, bool] = {
        "non_finite": not finite.all(),
        "flat_channel": bool((finite & ~alive).any()),
        "short": is_short(signal),
        "saturated": any(_saturated(channel) for channel in signal.samples[alive]),
        "isolated_peaks": any(_isolated_peaks(channel) for channel in x),
    }
    return Quality(
        usable=not (found["non_finite"] or found["flat_channel"] or found["short"]),
        issues=tuple(issue for issue, there in found.items() if there),
    )


def is_short(signal: Signal) -> bool:
    """It does not fill one window of the networks, or it does not have the samples that the entropy reads."""
    return signal.samples.shape[1] < CHECKS.least_samples or signal.seconds < CHECKS.least_seconds


def standard(signal: Signal) -> tuple[Single, Flags]:
    """The channels that can be measured, without mean and with an effective value of one, and which ones they are.

    The others are flat, or have something that is not a number. A sensor whose last digit flickers is also flat.
    """
    alive = np.array(
        [np.isfinite(channel).all() and len(np.unique(channel)) >= CHECKS.least_values for channel in signal.samples],
        dtype=np.bool_,
    )
    if not alive.any():
        return np.empty((0, signal.samples.shape[1]), dtype=np.float32), alive
    chosen = signal.samples[alive].astype(np.float64)
    chosen -= chosen.mean(axis=1, keepdims=True)
    return (chosen / chosen.std(axis=1, keepdims=True)).astype(np.float32), alive


def _saturated(channel: Single) -> bool:
    """Whatever goes beyond the limit of a sensor is stored as the limit, which appears much more than the next value.

    In vibration that fits, the extremes are the rarest values. In a tone they are not, but a sine only spends
    sqrt(2) / (2 - sqrt(2)) = 2.4 times as long in the last step of the converter as in the one before.
    """
    _, times = np.unique(channel, return_counts=True)
    return any(limit >= CHECKS.repeated * following for limit, following in (times[:2], times[:-3:-1]))


def _isolated_peaks(x: Single) -> bool:
    """A strike makes the structure ring, so its neighbours are high too. An electrical interference is one sample."""
    distance = np.abs(x - median_filter(x, CHECKS.neighbours, mode="mirror"))
    places = np.flatnonzero(distance > CHECKS.peak)
    around = sliding_window_view(np.pad(distance, CHECKS.neighbours // 2), CHECKS.neighbours)[places]
    return bool(((around > CHECKS.quiet * distance[places, None]).sum(axis=1) == 1).any())
