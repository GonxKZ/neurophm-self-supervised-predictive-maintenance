"""Bearings made of numbers, without signals: enough for everything that reads histories and trajectories."""

from dataclasses import replace

import numpy as np

from neurophm.contracts.health import HealthRule
from neurophm.contracts.trajectories import Case, Ending, History
from neurophm.health.onset import find_onsets
from neurophm.health.trajectory import build_trajectory


def wearing(name: str = "toy/0", life: int = 100, start: int = 52, every: float = 1.0) -> History:
    """A flat level until minute `start` and then a straight line up to ten times the healthy one.

    Two sensors, `life` records and `every` minutes between them.
    """
    minutes = np.arange(life, dtype=np.float64) * every
    level = np.maximum(0.0, (minutes - start) / (life * every - start))
    rms = 0.1 * 10 ** np.column_stack([level, level])
    return History(name, "a", minutes, rms, np.log10(rms).astype(np.float32), ("h", "v"))


def first(history: History, records: int) -> History:
    """What was known of that bearing after so many records."""
    speed = None if history.speed_hz is None else history.speed_hz[:records]
    return replace(
        history,
        minutes=history.minutes[:records],
        rms=history.rms[:records],
        inputs=history.inputs[:records],
        speed_hz=speed,
    )


def case(name: str = "toy/0", life: int = 100, start: int = 52, rule: HealthRule | None = None) -> Case:
    """The same bearing, stopped by its failure."""
    rule = rule or HealthRule()
    past = wearing(name, life, start)
    ending = Ending(float(past.minutes[-1]), failed=True)
    return Case(build_trajectory(past, rule), ending, find_onsets(past, rule))
