"""Metrics of a classification, from counts of records and from the probabilities of one class."""

import numpy as np

from neurophm.contracts.arrays import Double, Flags


def macro_f1(counts: Double) -> Double:
    """Mean of the F1 of each class. `counts` is [..., real, answered], and a class that is in neither does not count.

    There is another formula with the same name, the F1 of the mean precision and recall, and it can be half a point
    away from this one.
    """
    return _mean(2 * np.diagonal(counts, axis1=-2, axis2=-1), counts.sum(axis=-2) + counts.sum(axis=-1))


def balanced_accuracy(counts: Double) -> Double:
    """Mean share of the records of each real class that get it. The same for every class: chance is one over them."""
    return _mean(np.diagonal(counts, axis1=-2, axis2=-1), counts.sum(axis=-1))


def _mean(parts: Double, wholes: Double) -> Double:
    """[...] The mean of the shares of the classes that are there."""
    shares = np.divide(parts, wholes, out=np.zeros_like(wholes), where=wholes > 0)
    return shares.sum(axis=-1) / (wholes > 0).sum(axis=-1)


def average_precision(positive: Flags, scores: Double, weights: Double | None = None) -> Double:
    """Area under the precision-recall curve, as steps: joining the points with lines would promise too much.

    `weights` is [samples, rows] and gives one area for each of them, NaN in the ones without positives. Without it
    there is a single area.
    """
    order = np.argsort(-scores, kind="stable")
    ends = np.flatnonzero(np.diff(scores[order], append=np.nan) != 0)  # rows with the same score enter together
    weights = np.ones((1, len(scores))) if weights is None else weights
    given = np.cumsum(weights[:, order], axis=1)[:, ends]
    right = np.cumsum((weights * positive)[:, order], axis=1)[:, ends]
    precision = np.divide(right, given, out=np.zeros_like(right), where=given > 0)
    total = right[:, -1]
    area = (np.diff(right, prepend=0, axis=1) * precision).sum(axis=1)
    return np.divide(area, total, out=np.full(len(total), np.nan), where=total > 0)
