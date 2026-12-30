"""A lower bound of the remaining life that holds for whole bearings. The evaluation and the service share it."""

import math

import numpy as np

from neurophm.contracts.arrays import Double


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
