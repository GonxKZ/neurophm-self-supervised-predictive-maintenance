"""Finds out whether a model looks at the future."""

from collections.abc import Callable

import numpy as np

from neurophm.contracts.arrays import Double
from neurophm.contracts.trajectories import Trajectory

_CUTS = 20


def check_prefix(predict: Callable[[Trajectory], Double], trajectory: Trajectory, *, start: int = 15) -> None:
    """Raises if a row of `LifeModel.predict` or `Detector.score` changes when the later rows are removed.

    `start` is how many rows the healthy start takes, 15 at one a minute and 144 in IMS. A model may use them as a
    whole, to subtract their mean for example, so nothing is cut inside them.
    """
    whole, rows = predict(trajectory), len(trajectory.minutes)
    if len(whole) != rows:
        raise ValueError(f"{len(whole)} predictions for the {rows} rows of {trajectory.bearing}")
    if rows <= start:
        raise ValueError(f"{trajectory.bearing} has {rows} rows: there is nothing to remove after the first {start}")
    cuts = {int(cut) for cut in np.linspace(start, rows - 1, _CUTS)}
    if trajectory.alarm is not None:
        cuts |= {cut for cut in (trajectory.alarm, trajectory.alarm + 1) if start <= cut < rows}
    for cut in sorted(cuts):
        alone, before = predict(trajectory.until(cut)), whole[:cut]
        if alone.shape != before.shape:
            raise ValueError(f"{len(alone)} predictions for the first {cut} rows of {trajectory.bearing}")
        same = np.isclose(alone, before, rtol=1e-6, atol=1e-9, equal_nan=True).reshape(cut, -1).all(axis=1)
        if not same.all():
            row = int(np.flatnonzero(~same)[0])
            raise ValueError(
                f"it looks at the future: without the rows from {cut} on, row {row} of {trajectory.bearing} changes "
                f"from {before[row]} to {alone[row]}"
            )
