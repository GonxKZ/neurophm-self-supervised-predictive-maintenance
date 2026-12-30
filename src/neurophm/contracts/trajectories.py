"""The history of one bearing, row by row, and how it ended."""

from dataclasses import dataclass, replace
from typing import Self

import numpy as np

from neurophm.contracts.arrays import Double, Single


@dataclass(frozen=True, slots=True)
class History:
    """The records of one bearing in order of time, still in absolute values. Datasets and service both produce it."""

    bearing: str  # "xjtu-sy/1_1"
    condition: str
    minutes: Double  # [records] running time without stops, strictly increasing
    rms: Double  # [records, channels] with the mean removed; NaN where the sensor is missing
    inputs: Single  # [records, columns] indicators or representations; NaN where one could not be computed
    names: tuple[str, ...]  # one per column of `inputs`
    speed_hz: Double | None = None  # [records] NaN where it is not known

    def __post_init__(self) -> None:
        records = len(self.minutes)
        speeds = records if self.speed_hz is None else len(self.speed_hz)
        if self.rms.ndim != 2 or len(self.rms) != records or speeds != records:
            raise ValueError(f"{self.bearing}: the records do not match")
        if self.inputs.shape != (records, len(self.names)):
            raise ValueError(f"{self.bearing}: the columns do not match their names")
        for before, after in np.stack([self.minutes[:-1], self.minutes[1:]], axis=1):
            if not after > before:
                raise ValueError(f"{self.bearing}: the minutes of its records do not grow: {before} and then {after}")

    def until(self, records: int) -> Self:
        """The same bearing as it was known after so many records."""
        speed = None if self.speed_hz is None else self.speed_hz[:records]
        return replace(
            self, minutes=self.minutes[:records], rms=self.rms[:records], inputs=self.inputs[:records], speed_hz=speed
        )


@dataclass(frozen=True, slots=True)
class Trajectory:
    """What a prognosis model may look at. Row k holds what was known at `minutes[k]` and nothing later."""

    bearing: str
    condition: str
    minutes: Double  # [rows]
    level: Double  # [rows, channels] log10(RMS / healthy RMS); NaN where the sensor is missing
    inputs: Single  # [rows, columns] indicators or representations, already relative to the healthy start
    names: tuple[str, ...]  # one per column of `inputs`
    alarm: int | None  # first row in alarm; None if it never fired
    step_minutes: float  # nominal distance between rows; a step without records has no row, so `minutes` may jump

    def __post_init__(self) -> None:
        rows = len(self.minutes)
        if self.inputs.shape != (rows, len(self.names)) or self.level.shape[0] != rows:
            raise ValueError(f"{self.bearing}: rows and columns do not match")
        if self.alarm is not None and not 0 <= self.alarm < rows:
            raise ValueError(f"{self.bearing}: the alarm is outside the trajectory")

    def until(self, rows: int) -> Self:
        """The same bearing as it looked after `rows` rows."""
        fired = self.alarm if self.alarm is not None and self.alarm < rows else None
        return replace(
            self, minutes=self.minutes[:rows], level=self.level[:rows], inputs=self.inputs[:rows], alarm=fired
        )


@dataclass(frozen=True, slots=True)
class Ending:
    """When the bearing was stopped. Without a failure it only says that it would have lasted longer."""

    minute: float  # running time of the last valid record
    failed: bool

    def remaining(self, minutes: Double) -> Double:
        """Minutes left at each instant: the real value after a failure, a lower bound otherwise."""
        return self.minute - minutes


@dataclass(frozen=True, slots=True)
class Onsets:
    """Rows where the wear starts, by two definitions that need the whole trial. No dataset says the real one."""

    last_exit: int | None  # the row after the last one at the healthy level
    two_segments: int | None  # the cut that best separates a flat stretch from a line


@dataclass(frozen=True, slots=True)
class Case:
    """A bearing with what was only known at the end, for training and scoring. A prediction never receives one."""

    trajectory: Trajectory
    ending: Ending
    onsets: Onsets
