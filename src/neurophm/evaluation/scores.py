"""Turns predictions into lines of measures.csv. Every experiment uses these functions, so a name means one thing."""

import math
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import Literal

import numpy as np

from neurophm.contracts.arrays import Double, Index
from neurophm.contracts.life import from_log, to_log
from neurophm.contracts.runs import Measure
from neurophm.contracts.trajectories import Case

_NEAR_END = 256.0  # minutes left from which the main error counts
_BAND = 0.2  # alpha of the horizon and of alpha-lambda
_ROUNDING = 1e-9  # minutes: the trip to the logarithm and back is not exact


@dataclass(frozen=True, slots=True)
class Tag:
    """What identifies the measures of one trained model on one test side."""

    method: str
    seed: int
    split: str
    labels: int = 0
    draw: int = 0
    setting: str = ""

    def measure(self, bearing: str, metric: str, value: float) -> Measure:
        if not math.isfinite(value):
            raise ValueError(f"{metric} of {bearing} is {value}")
        return Measure(
            self.method, self.seed, self.split, bearing, metric, float(value), self.labels, self.draw, self.setting
        )


def life_scores(tag: Tag, cases: Sequence[Case], predictions: Sequence[Double]) -> list[Measure]:
    """Errors of each bearing after its alarm, and how well the bearings of a test side are ordered.

    `predictions` are what `LifeModel.predict` gave for each case. The last instant, with nothing left, does not count.
    """
    medians = [_median(tag, case, given) for case, given in zip(cases, predictions, strict=True)]
    measures = [
        tag.measure(case.trajectory.bearing, metric, value)
        for case, median in zip(cases, medians, strict=True)
        for metric, value in _errors(case, median)
    ]
    return [*measures, *_order(tag, "age", cases, medians), *_order(tag, "alarm", cases, medians)]


def _median(tag: Tag, case: Case, quantiles: Double) -> Double:
    """[rows] in minutes."""
    name, rows, alarm = case.trajectory.bearing, len(case.trajectory.minutes), case.trajectory.alarm
    if not case.ending.failed:
        raise ValueError(f"{name} did not fail, so nobody knows how long it would have lasted")
    if len(quantiles) != rows:
        raise ValueError(f"{len(quantiles)} predictions for the {rows} rows of {name}")
    if alarm is not None and not np.isfinite(quantiles[alarm:, 1]).all():
        raise ValueError(f"{tag.method} did not answer in every row of {name} after its alarm")
    return from_log(quantiles[:, 1])


def _errors(case: Case, median: Double) -> Iterator[tuple[str, float]]:
    alarm = case.trajectory.alarm
    left = case.ending.remaining(case.trajectory.minutes)
    counted = left > 0
    counted[: len(left) if alarm is None else alarm] = False
    near = counted & (left <= _NEAR_END)
    if near.any():
        error = median[near] - left[near]
        yield "mae_256", float(np.abs(error).mean())
        yield "mae_log_256", float(np.abs(to_log(median[near]) - to_log(left[near])).mean())
        yield "rmse_256", math.sqrt(float(np.square(error).mean()))
    if counted.any():
        yield "mae_all", float(np.abs(median - left)[counted].mean())
        yield "horizon", _horizon(left[counted], median[counted], case.ending.minute)
        yield "alpha_lambda", float(_half_way(left[counted], median[counted]))
    yield "instants_256", int(near.sum())


def _horizon(left: Double, median: Double, life: float) -> float:
    """Time left when the prediction enters for good in a band of `_BAND` times the whole life; 0 if it ends outside."""
    outside = np.flatnonzero(np.abs(median - left) > _BAND * life + _ROUNDING)
    first = int(outside[-1]) + 1 if len(outside) else 0
    return float(left[first]) if first < len(left) else 0.0


def _half_way(left: Double, median: Double) -> bool:
    """Whether the error is at most `_BAND` of what is left, half way between the first prediction and the end."""
    row = int(np.argmin(np.abs(left - left[0] / 2)))
    return bool(abs(median[row] - left[row]) <= _BAND * left[row] + _ROUNDING)


@dataclass(frozen=True, slots=True)
class _Line:
    bearing: str
    steps: Index  # since the origin of the comparison
    median: Double
    life: float  # minutes from that origin to the end


def _order(
    tag: Tag, origin: Literal["age", "alarm"], cases: Sequence[Case], medians: Sequence[Double]
) -> Iterator[Measure]:
    """Share of the pairs of different bearings that the model orders well, instant by instant.

    With "alarm" they are compared at the same time since each alarm; with "age", at the same age and before them.
    Instants of one bearing are never compared with each other: a clock would order all of those.
    """
    pairs: Counter[str] = Counter()
    ordered: dict[str, float] = {}
    lines = [_line(origin, case, median) for case, median in zip(cases, medians, strict=True)]
    for one, other in combinations(lines, 2):
        _, here, there = np.intersect1d(one.steps, other.steps, return_indices=True)
        if one.life == other.life or not len(here):
            continue
        agreement = np.sign(one.median[here] - other.median[there]) * math.copysign(1, one.life - other.life)
        for name in (one.bearing, other.bearing):
            pairs[name] += 1
            ordered[name] = ordered.get(name, 0.0) + float(np.mean((agreement + 1) / 2))
    for name, count in pairs.items():
        yield tag.measure(name, f"pairs_{origin}", count)
        yield tag.measure(name, f"ordered_{origin}", ordered[name])
    if pairs:
        yield tag.measure("*", f"c_index_{origin}", sum(ordered.values()) / pairs.total())


def _line(origin: Literal["age", "alarm"], case: Case, median: Double) -> _Line:
    trajectory = case.trajectory
    alarm = len(median) if trajectory.alarm is None else trajectory.alarm
    chosen = slice(alarm, None) if origin == "alarm" else slice(0, alarm)
    minutes, median = trajectory.minutes[chosen], median[chosen]
    counted = np.isfinite(median) & (case.ending.remaining(minutes) > 0)
    begin = float(minutes[0]) if len(minutes) else 0.0
    steps = np.rint((minutes[counted] - begin) / trajectory.step_minutes).astype(np.int64)
    return _Line(trajectory.bearing, steps, median[counted], case.ending.minute - begin)
