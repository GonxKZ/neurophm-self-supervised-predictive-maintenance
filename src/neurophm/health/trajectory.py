"""From the records of a bearing to the rows that the models read. Training and service call the same function."""

import numpy as np

from neurophm.config import UserError
from neurophm.contracts.arrays import Double, Flags, Index
from neurophm.contracts.health import HealthRule
from neurophm.contracts.trajectories import History, Trajectory
from neurophm.health.alarm import first_alarm, healthy, levels

_TOLERANCE = 0.05  # share of a step: clocks drift, and a record that is slightly early belongs to its own step


def present(history: History) -> Flags:
    """[records] False when no sensor worked: such a record does not count for anything."""
    return np.isfinite(history.rms).any(axis=1)


def rows_of(minutes: Double, rule: HealthRule) -> Index:
    """[records] The row of each record. A step without records has no row."""
    steps = np.floor((minutes - minutes[:1]) / rule.step_minutes + _TOLERANCE)
    return np.cumsum(np.diff(steps, prepend=steps[:1]) > 0, dtype=np.int64)


def level_of(history: History, rule: HealthRule) -> tuple[Double, Double]:
    """Minutes and level of the records that count."""
    kept = present(history)
    speed = None if history.speed_hz is None else history.speed_hz[kept]
    minutes = history.minutes[kept]
    return minutes, levels(minutes, history.rms[kept], rule, speed)


def build_trajectory(history: History, rule: HealthRule, *, relative: bool = True) -> Trajectory:
    """Looks for the alarm on the records and then makes one row per step: their mean and the minute of the last one.

    `relative` subtracts from every column its mean in the healthy start, which removes what identifies each bearing.
    """
    minutes, level = level_of(history, rule)
    if not len(minutes):
        raise UserError(f"{history.bearing}: no record has a working sensor")
    start = healthy(minutes, rule)
    if not start.any():
        raise UserError(f"{history.bearing}: every record is in the {rule.skip_minutes} minutes that the rule skips")
    inputs = history.inputs[present(history)].astype(np.float64)
    if relative:
        inputs = inputs - _mean(inputs[start], np.zeros(1, dtype=np.int64))
    rows = rows_of(minutes, rule)
    first = np.flatnonzero(np.diff(rows, prepend=-1))
    alarm = first_alarm(minutes, level, rule)
    return Trajectory(
        bearing=history.bearing,
        condition=history.condition,
        minutes=minutes[np.append(first[1:], len(minutes)) - 1],
        level=_mean(level, first),
        inputs=_mean(inputs, first).astype(np.float32),
        names=history.names,
        alarm=None if alarm is None else int(rows[alarm]),
        step_minutes=rule.step_minutes,
    )


def _mean(values: Double, first: Index) -> Double:
    """[groups, columns] Mean of the values that are not NaN in each group of consecutive records."""
    known = np.isfinite(values)
    count = np.add.reduceat(known, first, axis=0, dtype=np.float64)
    total = np.add.reduceat(np.where(known, values, 0.0), first, axis=0)
    return np.divide(total, count, out=np.full(total.shape, np.nan), where=count > 0)
