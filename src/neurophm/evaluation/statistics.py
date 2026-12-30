"""What a handful of bearings can say. The sample is the bearing: average its seeds and label orders beforehand."""

import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Literal, NamedTuple

import numpy as np
from scipy import stats

from neurophm.contracts.arrays import Double, Index

_HALF_MINUTE = 0.5  # added to both errors, so that one of almost zero does not rule over the rest


@dataclass(frozen=True, slots=True)
class Effect:
    """A quantity with one value per bearing: its mean, its 95 % interval and whether it exceeds a threshold."""

    value: float
    low: float
    high: float
    p: float  # one-sided: how often chance alone would leave it this far above the threshold
    wins: int  # bearings above zero
    bearings: int


@dataclass(frozen=True, slots=True)
class Reduction(Effect):
    """How much of the error of `reference` a method removes: 0.3 means 30 % less."""


def compare(method: Double, reference: Double, benches: Index, *, threshold: float = 0.0, seed: int = 0) -> Reduction:
    """One error per bearing, in minutes. `p` is the Wilcoxon one for a reduction larger than `threshold`."""
    if not len(method) == len(reference) == len(benches):
        raise ValueError(f"one value per bearing: {len(method)}, {len(reference)} and {len(benches)}")
    if min(method.min(initial=0), reference.min(initial=0)) < 0:
        raise ValueError("an error cannot be negative")
    gain = np.log((reference + _HALF_MINUTE) / (method + _HALF_MINUTE))
    found = effect(gain, benches, threshold=-math.log1p(-threshold), seed=seed)
    value, low, high = (-math.expm1(-x) for x in (found.value, found.low, found.high))
    return Reduction(value, low, high, found.p, found.wins, found.bearings)


def effect(
    values: Double,
    benches: Index,
    *,
    threshold: float = 0.0,
    seed: int = 0,
    test: Literal["signed_rank", "student"] = "signed_rank",
) -> Effect:
    """The mean of a quantity with one value per bearing, such as the difference between two methods.

    The signed-rank test assumes nothing about its shape, but with five bearings its p never falls below 1/32. The one
    of Student can, in exchange for assuming that the values spread more or less like a normal.
    """
    if len(values) < 2:
        raise ValueError("it takes at least two bearings to know how much they differ from each other")
    low, high = percentiles(values[draws(benches, seed)].mean(axis=1))
    p = signed_rank(values - threshold) if test == "signed_rank" else _student(values - threshold)
    return Effect(float(values.mean()), low, high, p, int((values > 0).sum()), len(values))


def draws(benches: Index, seed: int, times: int = 10_000) -> Index:
    """[times, bearings] The bearings of each new sample, by position: from each bench, as many as there are."""
    rng = np.random.default_rng(seed)
    members = [np.flatnonzero(benches == bench) for bench in np.unique(benches)]
    return np.concatenate([own[rng.integers(0, len(own), (times, len(own)))] for own in members], axis=1)


def resampled(benches: Index, seed: int, times: int) -> Double:
    """[times, bearings] The same new samples, as how many times each bearing is in each one."""
    drawn = draws(benches, seed, times)
    return np.stack([(drawn == bearing).sum(axis=1) for bearing in range(len(benches))], axis=1).astype(np.float64)


def percentiles(sample: Double) -> tuple[float, float]:
    """The 95 % interval of a quantity that was computed again in each new sample."""
    low, high = np.quantile(sample, [0.025, 0.975])
    return float(low), float(high)


def signed_rank(values: Double) -> float:
    """One-sided p of Wilcoxon for a median above zero. It is exact, also when some differences are the same.

    SciPy goes over to the normal approximation as soon as there is a tie, and with eight bearings that is a poor one.
    """
    values = np.round(values, 12)  # 0.1 + 0.2 and 0.3 are a tie
    values = values[values != 0]
    twice = np.rint(2 * stats.rankdata(np.abs(values))).astype(np.int64)  # ties share a rank that may end in a half
    ways = np.zeros(int(twice.sum()) + 1)  # in how many ways of giving the signs the positive ranks add up to each sum
    ways[0] = 1
    for rank in twice.tolist():
        ways[rank:] += ways[:-rank].copy()
    return float(ways[int(twice[values > 0].sum()) :].sum() / 2 ** len(values))


def _student(values: Double) -> float:
    if np.ptp(values) < 1e-12:  # nothing to divide by
        return 0.0 if values[0] > 1e-12 else 1.0
    return float(stats.ttest_1samp(values, 0.0, alternative="greater").pvalue)


def holm(p: Sequence[float]) -> list[float]:
    """The p of each test, corrected for having made all of them."""
    order = np.argsort(p)
    corrected = np.empty(len(p))
    corrected[order] = np.maximum.accumulate(np.asarray(p)[order] * np.arange(len(p), 0, -1))
    return np.minimum(corrected, 1.0).tolist()


class Permutation(NamedTuple):
    value: float  # with the real labels
    p: float  # share of the arrangements, the real one among them, that do at least as well
    chance: float  # 95th percentile of all of them: a result below it is what shuffled labels give
    arrangements: int


def permutation_test(
    labels: Index, score: Callable[[Index], float], *, most: int = 10_000, seed: int = 0
) -> Permutation:
    """Shuffles the labels between bearings in every possible way and scores again. `labels` has one per bearing.

    With more than `most` arrangements, that many are drawn, counting the real one.
    """
    total = math.factorial(len(labels))
    for count in np.unique_counts(labels).counts.tolist():
        total //= math.factorial(count)
    value = score(labels)
    if total <= most:
        scores = np.array([score(given) for given in _arrangements(labels)])
    else:
        rng = np.random.default_rng(seed)
        scores = np.array([value, *(score(rng.permutation(labels)) for _ in range(most - 1))])
    p = float((scores >= value - 1e-12).mean())
    return Permutation(value, p, float(np.quantile(scores, 0.95)), len(scores))


def _arrangements(labels: Index) -> Iterator[Index]:
    """Each different way of giving the same labels, once, from the one in order to the one in the opposite order."""
    row = np.sort(labels)
    while True:
        yield row.copy()
        rises = np.flatnonzero(row[:-1] < row[1:])
        if not len(rises):
            return
        last = rises[-1]
        other = np.flatnonzero(row > row[last])[-1]
        row[[last, other]] = row[[other, last]]
        row[last + 1 :] = row[last + 1 :][::-1].copy()


def share_interval(hits: float, total: float) -> tuple[float, float]:
    """Exact 95 % interval of a share (Clopper-Pearson): with 16 of 16 it starts at 0.79."""
    low = float(stats.beta.ppf(0.025, hits, total - hits + 1)) if hits > 0 else 0.0
    high = float(stats.beta.ppf(0.975, hits + 1, total - hits)) if hits < total else 1.0
    return low, high


class Rate(NamedTuple):
    """Events per hour."""

    value: float
    low: float  # exact 95 % interval with two sides (Garwood)
    high: float
    limit: float  # with one side, what can be stated with 95 % confidence: 3/hours when nothing happened


def rate(events: float, hours: float) -> Rate:
    if hours <= 0:
        raise ValueError(f"a rate needs hours, and there are {hours}")
    low = float(stats.chi2.ppf(0.025, 2 * events)) / 2 if events > 0 else 0.0
    high, limit = (float(stats.chi2.ppf(level, 2 * events + 2)) / 2 for level in (0.975, 0.95))
    return Rate(events / hours, low / hours, high / hours, limit / hours)
