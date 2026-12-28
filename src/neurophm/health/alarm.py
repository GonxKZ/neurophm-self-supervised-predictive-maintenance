"""The alarm: the level of vibration stays above `ratio` times the healthy one."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from neurophm.contracts.arrays import Double, Flags
from neurophm.contracts.health import HealthRule


def smooth(values: Double, length: int) -> Double:
    """Median of the last `length` values, or of those there are at the beginning. It only looks back."""
    if not len(values):
        return values
    padded = np.concatenate([np.full(length - 1, np.nan), values])
    return np.nanmedian(sliding_window_view(padded, length), axis=1)


def healthy(minutes: Double, rule: HealthRule) -> Flags:
    """The records of the healthy start: those of its minutes and never fewer than `least_records`."""
    if not len(minutes):
        return np.zeros(0, dtype=np.bool_)
    begin = int((minutes < float(minutes[0]) + rule.skip_minutes).sum())
    end = begin
    if begin < len(minutes):
        end = int((minutes < float(minutes[begin]) + rule.healthy_minutes).sum())
    chosen = np.zeros(len(minutes), dtype=np.bool_)
    chosen[begin : max(end, begin + rule.least_records)] = True
    return chosen


def levels(minutes: Double, rms: Double, rule: HealthRule, speed_hz: Double | None = None) -> Double:
    """[records, channels] log10(RMS / healthy RMS), corrected for speed if the rule says so. NaN without sensor."""
    logs = np.log10(np.where(rms > 0, rms, np.nan))
    if rule.speed_exponent and speed_hz is not None:
        logs = logs - rule.speed_exponent * np.log10(speed_hz)[:, None]
    start = logs[healthy(minutes, rule)]
    centre = np.array([np.median(c[np.isfinite(c)]) if np.isfinite(c).any() else np.nan for c in start.T])
    return logs - centre


def stable_start(minutes: Double, level: Double, rule: HealthRule) -> bool:
    """False if the smoothed level moves more than `stable_ratio` in the healthy start: it is not a reference."""
    for channel in level[healthy(minutes, rule)].T:
        start = smooth(channel[np.isfinite(channel)], rule.smoothing)
        if len(start) and np.ptp(start) > np.log10(rule.stable_ratio):
            return False
    return True


def first_alarm(minutes: Double, level: Double, rule: HealthRule) -> int | None:
    """Record at which the alarm fires in any channel, computed as the records arrive. It never goes off again."""
    fired: list[int] = []
    after = int(np.flatnonzero(healthy(minutes, rule)).max(initial=-1)) + 1
    for channel in level.T:
        present = np.flatnonzero(np.isfinite(channel))
        above = smooth(channel[present], rule.smoothing) > np.log10(rule.ratio)
        above &= present >= after
        if len(above) >= rule.consecutive:
            runs = sliding_window_view(above, rule.consecutive).all(axis=1)
            fired += [int(present[k + rule.consecutive - 1]) for k in np.flatnonzero(runs)[:1]]
    return min(fired, default=None)
