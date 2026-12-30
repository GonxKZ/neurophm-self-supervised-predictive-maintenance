"""Sample entropy at several scales: how hard it is to guess the next sample from the two before it.

The definition is the one of Richman and Moorman (2000): the same templates for the two lengths, and a pair matches when
no sample differs by more than the tolerance. Counting the matches is the slowest step of all the indicators, so it is
alone in `match_counts`.
"""

import math

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray

from neurophm.contracts.arrays import Double
from neurophm.signal.definition import ENTROPY, Entropy

_LAGS = 64  # compared at a time: with many more, the work leaves the cache of the processor


def match_counts(x: Double, r: float) -> tuple[int, int]:
    """Pairs of places where two samples in a row are alike, and in how many of them the third one is too.

    Two places i < j are alike if |x[i] - x[j]| <= r and |x[i + 1] - x[j + 1]| <= r. The last one is len(x) - 3.
    """
    places = len(x) - 2
    if places < 2:
        raise ValueError(f"the entropy needs at least 4 samples, got {len(x)}")
    if not r > 0:
        raise ValueError(f"the tolerance has to be positive, got {r}")
    padded = np.concatenate([x, np.full(_LAGS, np.inf)])  # nothing is like what comes after the end
    distance = np.empty((_LAGS, len(x)))
    pairs = triples = 0
    for lag in range(1, places, _LAGS):
        rows, columns = min(_LAGS, places - lag), len(x) - lag
        apart = distance[:rows, :columns]
        # Row k holds the distance from each sample to the one that comes lag + k later
        np.subtract(sliding_window_view(padded[lag:], columns)[:rows], x[:columns], out=apart)
        close = np.abs(apart, out=apart) <= r
        two = close[:, :-2] & close[:, 1:-1]
        triples += int(np.count_nonzero(two & close[:, 2:]))
        late = np.arange(1, rows)  # here the second sample is the last of the signal, and there is no third
        pairs += int(np.count_nonzero(two)) - int(np.count_nonzero(two[late, places - lag - late]))
    return pairs, triples


def sample_entropy(x: Double, r: float) -> float:
    """NaN if nothing matches: the signal is too short, or the tolerance too small, to say anything."""
    pairs, triples = match_counts(x, r)
    return -math.log(triples / pairs) if triples else math.nan


def coarse(x: Double, scale: int) -> Double:
    """The mean of every `scale` samples in a row. The end that does not fill a block is dropped."""
    return x[: len(x) // scale * scale].reshape(-1, scale).mean(axis=1)


def multiscale_entropy(x: NDArray[np.floating], by: Entropy = ENTROPY) -> Double:
    """[..., scales] The tolerance comes from the first samples of each row and is the same at every scale."""
    start = x[..., : by.samples].astype(np.float64)
    values = np.empty((*x.shape[:-1], by.scales))
    for at in np.ndindex(x.shape[:-1]):
        r = by.tolerance * float(start[at].std())
        values[at] = [sample_entropy(coarse(start[at], scale), r) for scale in range(1, by.scales + 1)]
    return values
