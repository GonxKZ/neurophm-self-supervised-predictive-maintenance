"""When the wear started, seen from the end. Only for labels and scores: it uses the whole trial."""

import numpy as np

from neurophm.contracts.arrays import Double
from neurophm.contracts.health import HealthRule
from neurophm.contracts.trajectories import History, Onsets
from neurophm.health.alarm import healthy, smooth
from neurophm.health.trajectory import level_of, rows_of

_LEAST_DEVIATION = 0.02  # in log10, about 5 %: after a very quiet start any change would look like an onset
_SHORTEST = 5  # records on each side of the cut


def find_onsets(history: History, rule: HealthRule) -> Onsets:
    """In rows of the trajectory that `build_trajectory` makes with the same history and rule."""
    minutes, level = level_of(history, rule)
    rows = rows_of(minutes, rule)
    found = [None if record is None else int(rows[record]) for record in (_exit(minutes, level, rule), _cut(level))]
    return Onsets(*found)


def _exit(minutes: Double, level: Double, rule: HealthRule) -> int | None:
    """Record after the last one at the healthy level, in the channel that leaves it first."""
    chosen = healthy(minutes, rule)
    found: list[int] = []
    for channel in level.T:
        present = np.flatnonzero(np.isfinite(channel))
        smoothed = smooth(channel[present], rule.smoothing)
        start = smoothed[chosen[present]]
        if not len(start):
            continue
        middle = float(np.median(start))
        deviation = max(1.4826 * float(np.median(np.abs(start - middle))), _LEAST_DEVIATION)
        inside = np.flatnonzero(smoothed <= middle + 3 * deviation)
        after = int(inside[-1]) + 1 if len(inside) else 0
        if after < len(present):
            found.append(int(present[after]))
    return min(found, default=None)


def _cut(level: Double) -> int | None:
    """The cut with the least squared error between a constant and a line that follows it, on the loudest channel.

    Only the records with a known level count: a single NaN would spread through the sums to every cut.
    """
    loudest = np.fmax.reduce(level, axis=1)
    known = np.flatnonzero(np.isfinite(loudest))
    x, y, n = known.astype(np.float64), loudest[known], len(known)
    if n < 2 * _SHORTEST:
        return None
    before = np.zeros((5, n + 1))
    before[:, 1:] = np.cumsum([y, y * y, x, x * x, x * y], axis=1)
    cuts = np.arange(_SHORTEST, n - _SHORTEST + 1)
    right = before[:, [n]] - before[:, cuts]
    count = n - cuts
    flat = before[1, cuts] - before[0, cuts] ** 2 / cuts
    sxx = right[3] - right[2] ** 2 / count
    sxy = right[4] - right[2] * right[0] / count
    line = right[1] - right[0] ** 2 / count - sxy**2 / sxx
    return int(known[cuts[np.argmin(flat + line)]])
