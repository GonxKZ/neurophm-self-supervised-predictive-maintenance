"""Turns predictions into lines of measures.csv. Every experiment uses these functions, so a name means one thing."""

import math
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import Literal

import numpy as np

from neurophm.contracts.arrays import Double, Flags, Index
from neurophm.contracts.faults import Records
from neurophm.contracts.life import QUANTILES, from_log, to_log
from neurophm.contracts.runs import Measure
from neurophm.contracts.trajectories import Case
from neurophm.evaluation.detection import Trial, episodes, trials
from neurophm.evaluation.faults import average_precision
from neurophm.evaluation.life import alpha_lambda, horizon, quantile_loss
from neurophm.evaluation.statistics import percentiles, resampled

_NEAR_END = 256.0  # minutes left from which the main error counts
_ROUNDING = 1e-9  # minutes: the trip to the logarithm and back is not exact
_LEAST_PROBABILITY = 1e-6  # so that being sure and wrong costs a lot, and not everything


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
    counted = [_after_the_alarm(tag, case, given) for case, given in zip(cases, predictions, strict=True)]
    measures = [
        tag.measure(case.trajectory.bearing, metric, value)
        for case, given, rows in zip(cases, predictions, counted, strict=True)
        for metric, value in _errors(case, given, rows)
    ]
    medians = [from_log(given[:, 1]) for given in predictions]
    return [*measures, *_order(tag, "age", cases, medians), *_order(tag, "alarm", cases, medians)]


def bound_scores(tag: Tag, cases: Sequence[Case], lows: Sequence[Double], reaction_minutes: float) -> list[Measure]:
    """Whether a lower bound kept its promise in each bearing, and how much life it leaves to use.

    `lows` are the bounds of each case in log(1 + minutes), as `cross_bound` gives them. The promise, "either less than
    `reaction_minutes` are left or at least these ones are", is only at stake after the alarm and while that many are.
    A bearing without any such instant cannot break it and does not count as a success.
    """
    return [
        tag.measure(case.trajectory.bearing, metric, value)
        for case, low in zip(cases, lows, strict=True)
        for metric, value in _promise(case, low, _after_the_alarm(tag, case, low), reaction_minutes)
    ]


def fault_scores(tag: Tag, test: Records, probabilities: Double) -> list[Measure]:
    """How many records of each bearing got each answer, after averaging the windows of a record.

    The Macro-F1, the balanced accuracy and the matrix come from those counts. What is not there is a zero.
    """
    if len(probabilities) != len(test.targets):
        raise ValueError(f"{len(probabilities)} answers for {len(test.targets)} rows")
    if (test.targets < 0).any():
        raise ValueError("a row without its real label cannot be scored")
    names, bearing = np.unique(test.bearings, return_inverse=True)
    records, record = np.unique(np.column_stack([bearing, test.records]), axis=0, return_inverse=True)
    share = np.zeros((len(records), probabilities.shape[1]))
    np.add.at(share, record, probabilities)
    share /= np.bincount(record)[:, None]
    real = np.empty(len(records), dtype=np.int64)
    real[record] = test.targets
    owner, answered = records[:, 0], share.argmax(axis=1)
    lost = -np.log(np.maximum(share[np.arange(len(records)), real], _LEAST_PROBABILITY))
    measures: list[Measure] = []
    for number, name in enumerate(names.tolist()):
        own = owner == number
        given = Counter(zip(real[own].tolist(), answered[own].tolist(), strict=True))
        for (one, other), count in sorted(given.items()):
            measures.append(tag.measure(name, f"count_{test.classes[one]}_as_{test.classes[other]}", count))
        measures.append(tag.measure(name, "log_loss", float(lost[own].mean())))
    for number, name in enumerate(test.classes):
        measures += _area(tag, name, real == number, share[:, number], owner)
    return measures


def detector_scores(tag: Tag, cases: Sequence[Case], scores: Sequence[Double], threshold: float) -> list[Measure]:
    """When each machine was warned, and how often without a reason. The alarm is on while the score is above.

    `scores` are what `Detector.score` gave for each case, NaN while it cannot answer: a detector that is still
    learning the healthy start says so, and those hours do not count as hours without a false alarm. The four sensors
    of an IMS trial are one machine. An alarm from before the wear is false and is never counted as a lead.
    """
    machines = trials(cases, scores)
    measures = [
        tag.measure(machine.name, metric, value)
        for machine in machines
        for metric, value in _warnings(machine, threshold)
    ]
    worn = [machine.minutes >= machine.worn_for_sure() for machine in machines]
    counted = [np.isfinite(m.scores) & (m.healthy() | sure) for m, sure in zip(machines, worn, strict=True)]
    return [
        *measures,
        *_area(
            tag,
            "worn",
            np.concatenate([sure[rows] for sure, rows in zip(worn, counted, strict=True)]),
            np.concatenate([machine.scores[rows] for machine, rows in zip(machines, counted, strict=True)]),
            np.repeat(np.arange(len(machines)), [int(rows.sum()) for rows in counted]),
        ),
    ]


def _after_the_alarm(tag: Tag, case: Case, given: Double) -> Flags:
    """[rows] The ones that count: after the alarm and with something left. All of them must have an answer."""
    name, rows, alarm = case.trajectory.bearing, len(case.trajectory.minutes), case.trajectory.alarm
    if not case.ending.failed:
        raise ValueError(f"{name} did not fail, so nobody knows how long it would have lasted")
    if len(given) != rows:
        raise ValueError(f"{len(given)} predictions for the {rows} rows of {name}")
    if alarm is not None and np.isnan(given[alarm:]).any():
        raise ValueError(f"{tag.method} did not answer in every row of {name} after its alarm")
    counted = case.ending.remaining(case.trajectory.minutes) > 0
    counted[: rows if alarm is None else alarm] = False
    return counted


def _errors(case: Case, quantiles: Double, counted: Flags) -> Iterator[tuple[str, float]]:
    left = case.ending.remaining(case.trajectory.minutes)
    low, median, high = from_log(quantiles).T
    near = counted & (left <= _NEAR_END)
    if near.any():
        error = median[near] - left[near]
        yield "mae_256", float(np.abs(error).mean())
        yield "mae_log_256", float(np.abs(to_log(median[near]) - to_log(left[near])).mean())
        yield "rmse_256", math.sqrt(float(np.square(error).mean()))
        losses = [quantile_loss(to_log(left[near]), quantiles[near, k], level) for k, level in enumerate(QUANTILES)]
        yield "quantile_loss_256", float(np.mean(losses))
        yield "width_256", float((high - low)[near].mean())
    if counted.any():
        yield "mae_all", float(np.abs(median - left)[counted].mean())
        yield "horizon", horizon(left[counted], median[counted], case.ending.minute)
        yield "alpha_lambda", float(alpha_lambda(left[counted], median[counted]))
    yield "instants_256", int(near.sum())


def _promise(case: Case, low: Double, counted: Flags, reaction_minutes: float) -> Iterator[tuple[str, float]]:
    left = case.ending.remaining(case.trajectory.minutes)
    at_stake = counted & (left >= reaction_minutes)
    if at_stake.any():
        bound, real = from_log(low[at_stake]), left[at_stake]
        kept = bound <= real + _ROUNDING
        yield "bound_broken", float(not kept.all())
        yield "bound_held", float(kept.mean())
        yield "usable_life", float(np.median(np.minimum(bound, real) / real))
    yield "bound_instants", int(at_stake.sum())


def _warnings(machine: Trial, threshold: float) -> Iterator[tuple[str, float]]:
    healthy, alarm = machine.healthy(), machine.scores > threshold
    yield "healthy_hours", float(healthy.sum()) * machine.step / 60
    yield "alarm_hours", float((healthy & alarm).sum()) * machine.step / 60
    yield "episodes", episodes(machine, healthy & alarm)
    if machine.end is None:
        return
    warned = machine.minutes[alarm & ~healthy]
    yield "undetected", float(not len(warned))
    yield "lead_minutes", machine.end - float(warned[0]) if len(warned) else 0.0
    for name, onset in (("delay_last_exit", machine.last_exit), ("delay_two_segments", machine.two_segments)):
        if len(warned) and onset is not None:
            yield name, float(warned[0]) - onset


def _area(tag: Tag, name: str, positive: Flags, scores: Double, owner: Index) -> Iterator[Measure]:
    """The PR-AUC of one class, its interval by drawing bearings and what chance would give: the share of positives."""
    if not len(positive):
        return
    yield tag.measure("*", f"positives_{name}", float(positive.mean()))
    if positive.all() or not positive.any():
        return
    (value,) = average_precision(positive, scores)
    yield tag.measure("*", f"pr_auc_{name}", value)
    bearings, own = np.unique(owner, return_inverse=True)
    if len(bearings) > 1:
        times = resampled(np.zeros(len(bearings), dtype=np.int64), seed=0, times=1000)
        sample = average_precision(positive, scores, times[:, own])
        for side, limit in zip(("low", "high"), percentiles(sample[np.isfinite(sample)]), strict=True):
            yield tag.measure("*", f"pr_auc_{name}_{side}", limit)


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
