"""Metrics of a prediction of remaining life along one bearing. They are defined here and nowhere else.

`left` is what was really left at each instant and `predicted` what the model said, both in minutes. Which instants
count is decided in `scores.py`, the same for every method.
"""

import math

import numpy as np

from neurophm.contracts.arrays import Double

BAND = 0.2  # alpha of the horizon and of alpha-lambda
_ROUNDING = 1e-9  # minutes: the trip to the logarithm and back is not exact


def horizon(left: Double, predicted: Double, life: float) -> float:
    """Time left when the prediction enters for good in a band of `BAND` times the whole life; 0 if it ends outside."""
    outside = np.flatnonzero(np.abs(predicted - left) > BAND * life + _ROUNDING)
    first = int(outside[-1]) + 1 if len(outside) else 0
    return float(left[first]) if first < len(left) else 0.0


def alpha_lambda(left: Double, predicted: Double) -> bool:
    """Whether the error is at most `BAND` of what is left, half way between the first prediction and the end."""
    row = int(np.argmin(np.abs(left - left[0] / 2)))
    return bool(abs(predicted[row] - left[row]) <= BAND * left[row] + _ROUNDING)


def relative_accuracy(left: Double, predicted: Double) -> Double:
    """1 when the prediction is right, and below 0 when it is wrong by more than what was left."""
    return 1 - np.abs(left - predicted) / left


def convergence(minutes: Double, errors: Double) -> float:
    """Distance from the start of the curve of errors to its centre of mass: it is smaller if they fall sooner."""
    steps = np.diff(minutes)
    area = float(steps @ errors[:-1])
    if area == 0:
        return 0.0
    along = float(np.diff(minutes**2) @ errors[:-1]) / 2 / area
    up = float(steps @ errors[:-1] ** 2) / 2 / area
    return math.hypot(along - float(minutes[0]), up)


def phm2012(left: Double, predicted: Double) -> Double:
    """Score of the challenge of FEMTO: a half for being 5 % late or 20 % early. It only means something there."""
    error = 100 * (left - predicted) / left
    return 0.5 ** np.where(error > 0, error / 20, -error / 5)


def quantile_loss(true: Double, predicted: Double, level: float) -> Double:
    """The error that a quantile minimises: at 0.1, saying too much costs nine times more than saying too little."""
    short = true - predicted
    return np.maximum(level * short, (level - 1) * short)
