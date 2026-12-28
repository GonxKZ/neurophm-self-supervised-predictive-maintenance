"""What the vibration level says at each row. Baselines, trees and service read the same six columns."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from neurophm.contracts.arrays import Double
from neurophm.contracts.trajectories import Trajectory

LEVEL_FEATURES = ("level", "level_slope_5", "level_slope_10", "level_slope_20", "level_max", "log_rows_since_alarm")


def level_features(trajectory: Trajectory) -> Double:
    """[rows, 6]. Row k only uses rows up to k. Slopes are per minute; the last column is 0 before the alarm."""
    known = np.isfinite(trajectory.level)
    level = np.where(known, trajectory.level, 0.0).sum(axis=1) / known.sum(axis=1)
    smoothed = np.nanmean(_last(level, 5), axis=1)
    rows = np.arange(len(level))
    since = np.zeros(len(level)) if trajectory.alarm is None else np.maximum(rows - trajectory.alarm, 0)
    slopes = [_slope(trajectory.minutes, level, length) for length in (5, 10, 20)]
    return np.stack([smoothed, *slopes, np.maximum.accumulate(smoothed), np.log1p(since)], axis=1)


def _last(values: Double, length: int) -> Double:
    """[rows, length] The last values at each row, with NaN where there were not enough."""
    return sliding_window_view(np.concatenate([np.full(length - 1, np.nan), values]), length)


def _slope(minutes: Double, values: Double, length: int) -> Double:
    x = _last(minutes, length)
    y = _last(values, length)
    x = x - np.nanmean(x, axis=1, keepdims=True)
    spread = np.nansum(x * x, axis=1)
    return np.divide(np.nansum(x * y, axis=1), spread, out=np.zeros(len(values)), where=spread > 0)
