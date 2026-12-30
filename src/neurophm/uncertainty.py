"""Answers that keep a promise in whole bearings: a lower bound of the remaining life, a set of faults, a probability.

The evaluation and the service share them, and that is why they only need NumPy. The unit is always the bearing: a
thousand rows of nine bearings are nine data, not nine thousand. All of it assumes that a new one is like those.
"""

import math
from typing import NamedTuple

import numpy as np

from neurophm.contracts.arrays import Double, Flags, Index


def margin(low: Double, true: Double, reaction_minutes: float) -> float | None:
    """Largest overestimate of one bearing, in log(1 + minutes), while at least `reaction_minutes` are left.

    `low` comes from a model that has not seen the bearing, with NaN before its alarm. None if the bearing never had
    that time after it: such a bearing does not calibrate.
    """
    counted = np.isfinite(low) & (true >= math.log1p(reaction_minutes))
    return float((low - true)[counted].max()) if counted.any() else None


def cross_bound(lows: Double, margins: Double, miscoverage: float) -> Double:
    """[rows]. `lows` is [bearings, rows]: row i comes from a model that did not see calibration bearing i.

    Minus infinity, which promises nothing, when there are too few bearings for that miscoverage. A model that did not
    answer (NaN) counts as the lowest: the sort would leave it above all the others.
    """
    # 0.29 x 100 gives 28.999999999999996, and rounding a miscoverage of almost 1 would ask for one more than there are
    position = min(math.floor(round(miscoverage * (len(margins) + 1), 9)), len(margins))
    if position == 0:
        return np.full(lows.shape[1], -np.inf)
    corrected = np.where(np.isnan(lows), -np.inf, lows) - margins[:, None]
    return np.sort(corrected, axis=0)[position - 1]


def conformal_quantile(scores: Double, miscoverage: float) -> float:
    """What the score of a new bearing exceeds with a probability of `miscoverage` at most. One score per bearing.

    Infinity when there are too few: 4 are enough for 80 %, 9 for 90 % and 19 for 95 %.
    """
    position = max(1, math.ceil(round((1 - miscoverage) * (len(scores) + 1), 9)))
    return float(np.sort(scores)[position - 1]) if position <= len(scores) else math.inf


def single_bound(low: Double, margins: Double, miscoverage: float) -> Double:
    """[rows]. The same promise as `cross_bound` with one model, for when enough bearings were kept apart for it."""
    return np.where(np.isnan(low), -np.inf, low) - conformal_quantile(margins, miscoverage)


def fault_threshold(real: Double, bearings: Index, miscoverage: float) -> float:
    """How far from 1 the probability of a label may be for it to enter the set of `fault_set`.

    `real` is what each record of the calibration bearings gave to its real label. The worst record of each bearing
    counts, so the promise is for all the records of a new one at once. With too few bearings every label enters.
    """
    worst = [1 - float(real[bearings == bearing].min()) for bearing in np.unique(bearings)]
    return min(1.0, conformal_quantile(np.array(worst), miscoverage))


def fault_set(probabilities: Double, threshold: float) -> Flags:
    """[..., labels] The ones that cannot be ruled out. The most likely one is always there."""
    return (1 - probabilities <= threshold) | (probabilities == probabilities.max(axis=-1, keepdims=True))


class Calibration(NamedTuple):
    """Turns a score into log-odds: `slope * score + offset`. They fold into the weights and the bias of a head."""

    slope: float
    offset: float
    prevalence: float  # share of positive rows behind them, each bearing with the same weight


def calibrate(scores: Double, positive: Flags, bearings: Index) -> Calibration:
    """Platt's logistic fit on bearings that the score has not seen, each with the same weight.

    Its targets are not 0 and 1 but what so few bearings allow to say: with three that were damaged, four fifths.
    Without that, scores that separate the calibration bearings would end in a probability of 1 for almost everything.
    """
    _, owner, rows = np.unique(bearings, return_inverse=True, return_counts=True)
    weights = 1 / rows[owner]
    sick, sound = len(np.unique(owner[positive])), len(np.unique(owner[~positive]))
    if not sick or not sound:
        raise ValueError("the calibration bearings are all of one kind")
    target = np.where(positive, (sick + 1) / (sick + 2), 1 / (sound + 2))
    middle, spread = float(scores.mean()), float(scores.std()) or 1.0
    design = np.stack([(scores - middle) / spread, np.ones(len(scores))], axis=1)

    def loss(answer: Double) -> float:
        odds = design @ answer
        return float(weights @ (np.logaddexp(0, odds) - target * odds))

    answer = np.zeros(2)
    for _ in range(100):  # Newton: the loss is convex, and a step that does not lower it is cut in half
        share = 1 / (1 + np.exp(-(design @ answer)))
        slope = design.T @ (weights * (share - target))
        bend = (design.T * (weights * share * (1 - share))) @ design + 1e-12 * np.eye(2)
        step = np.linalg.solve(bend, slope)
        while loss(answer - step) > loss(answer) and np.abs(step).max() > 1e-12:
            step = step / 2
        answer = answer - step
        if np.abs(step).max() < 1e-10:
            break
    slope, offset = float(answer[0]) / spread, float(answer[1])
    return Calibration(slope, offset - slope * middle, float(weights @ positive / weights.sum()))


def with_prevalence(probability: Double, assumed: float, real: float) -> Double:
    """The same evidence where the damage is more or less frequent than in the bearings that calibrated it.

    Both are shares between 0 and 1. In a plant where one bearing in a hundred is damaged, 0.9 out of a calibration
    with half of them damaged is 0.08.
    """
    if not (0 < assumed < 1 and 0 < real < 1):
        raise ValueError(f"a prevalence is between 0 and 1, without reaching them: {assumed} and {real}")
    damaged, healthy = probability * real / assumed, (1 - probability) * (1 - real) / (1 - assumed)
    return damaged / (damaged + healthy)
