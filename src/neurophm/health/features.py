"""What the vibration level says at each row. Baselines, trees and service read the same six columns."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from neurophm.contracts.arrays import Double
from neurophm.contracts.trajectories import Trajectory

LEVEL_FEATURES = ("level", "level_slope_5", "level_slope_10", "level_slope_20", "level_max", "log_rows_since_alarm")


def mean_of_known(values: Double) -> Double:
    """Mean over the second axis of the values that are known; NaN where there are none."""
    known = np.isfinite(values)
    total = np.where(known, values, 0.0).sum(axis=1)
    return np.divide(total, known.sum(axis=1), out=np.full(total.shape, np.nan), where=known.any(axis=1))


def level_features(trajectory: Trajectory) -> Double:
    """[rows, 6]. Row k only uses rows up to k. Slopes are per minute; the last column is 0 before the alarm.

    A row where no sensor has a level does not count, and `level` and `level_max` are NaN until there is one.
    """
    level = mean_of_known(trajectory.level)
    smoothed = mean_of_known(_last(level, 5))
    rows = np.arange(len(level))
    since = np.zeros(len(level)) if trajectory.alarm is None else np.maximum(rows - trajectory.alarm, 0)
    slopes = [_slope(trajectory.minutes, level, length) for length in (5, 10, 20)]
    return np.stack([smoothed, *slopes, np.fmax.accumulate(smoothed), np.log1p(since)], axis=1)


def _last(values: Double, length: int) -> Double:
    """[rows, length] The last values at each row, with NaN where there were not enough."""
    return sliding_window_view(np.concatenate([np.full(length, np.nan), values]), length)[1:]


def _slope(minutes: Double, values: Double, length: int) -> Double:
    y = _last(values, length)
    x = np.where(np.isfinite(y), _last(minutes, length), np.nan)
    x = x - mean_of_known(x)[:, None]
    spread = np.nansum(x * x, axis=1)
    return np.divide(np.nansum(x * y, axis=1), spread, out=np.zeros(len(values)), where=spread > 0)
