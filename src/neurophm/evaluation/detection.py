"""What counts as a false alarm and since when a warning is true, the same for every detector.

No dataset says when the damage started. There are two definitions, `Onsets`, and here the earlier one is used: what
comes before both is healthy, and an alarm there is false. What comes after it can no longer be called false.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from neurophm.contracts.arrays import Double, Flags
from neurophm.contracts.trajectories import Case

JOINED = 5.0  # minutes: two alarms with a pause this long or shorter between them are the same episode


@dataclass(frozen=True, slots=True)
class Trial:
    """The bearings that turn on the same shaft, as one machine: its hours count once and any of them can warn."""

    name: str  # "ims/3" for "ims/3-1" and the other three; in the rest, the bearing
    minutes: Double  # [rows]
    scores: Double  # [rows] the highest of its bearings; NaN while no detector can answer, as in the healthy start
    step: float  # minutes that each row stands for
    last_exit: float | None  # minute of the first onset by each definition
    two_segments: float | None
    end: float | None  # minute of the failure; None if none of its bearings failed

    def healthy(self) -> Flags:
        """[rows] Those with an answer from before the wear."""
        return np.isfinite(self.scores) & (self.minutes < self.worn_from())

    def worn_from(self) -> float:
        """The earlier onset. Without any, no row is known to be healthy."""
        return min(self._onsets(), default=-np.inf)

    def worn_for_sure(self) -> float:
        """The later onset. The rows between both are neither healthy nor worn."""
        return max(self._onsets(), default=np.inf)

    def _onsets(self) -> list[float]:
        return [minute for minute in (self.last_exit, self.two_segments) if minute is not None]


def trials(cases: Sequence[Case], scores: Sequence[Double]) -> list[Trial]:
    """`scores` are what `Detector.score` gave for each case."""
    members: dict[str, list[tuple[Case, Double]]] = {}
    for case, given in zip(cases, scores, strict=True):
        bearing, rows = case.trajectory.bearing, len(case.trajectory.minutes)
        if len(given) != rows:
            raise ValueError(f"{len(given)} scores for the {rows} rows of {bearing}")
        if not np.isfinite(given).any():
            raise ValueError(f"the detector never answers in {bearing}")
        members.setdefault(re.sub(r"-\d+$", "", bearing), []).append((case, given))
    return [_joined(name, own) for name, own in members.items()]


def _joined(name: str, own: list[tuple[Case, Double]]) -> Trial:
    minutes = np.unique(np.concatenate([case.trajectory.minutes for case, _ in own]))
    highest = np.full(len(minutes), np.nan)
    for case, given in own:
        rows = np.searchsorted(minutes, case.trajectory.minutes)
        highest[rows] = np.fmax(highest[rows], given)
    failed = [case for case, _ in own if case.ending.failed]
    first = float(minutes[np.flatnonzero(np.isfinite(highest))[0]])

    def onset(rows: list[tuple[Case, int | None]]) -> float | None:
        """The healthy start is what the wear is measured against, so an onset inside it says nothing."""
        found = [float(case.trajectory.minutes[row]) for case, row in rows if row is not None]
        return min((minute for minute in found if minute > first), default=None)

    # Without a failure nobody knows which bearing was wearing, if any
    guilty = failed or [case for case, _ in own]
    return Trial(
        name=name,
        minutes=minutes,
        scores=highest,
        step=own[0][0].trajectory.step_minutes,
        last_exit=onset([(case, case.onsets.last_exit) for case in guilty]),
        two_segments=onset([(case, case.onsets.two_segments) for case in guilty]),
        end=min((case.ending.minute for case in failed), default=None),
    )


def episodes(trial: Trial, alarm: Flags) -> int:
    """How many times the alarm fires in those rows, counting as one what fires again after `JOINED` minutes or less."""
    fired = trial.minutes[alarm]
    pauses = np.diff(fired) - trial.step
    return int((pauses > JOINED + 1e-6).sum()) + int(len(fired) > 0)
