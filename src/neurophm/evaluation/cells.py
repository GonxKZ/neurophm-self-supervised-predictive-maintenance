"""What each cell of a table says: a mean, a share or a comparison with its 95 % interval, written as in Spanish."""

from collections import defaultdict
from collections.abc import Callable
from typing import Literal, NamedTuple

import numpy as np

from neurophm.config import UserError
from neurophm.contracts.arrays import Double
from neurophm.evaluation.faults import balanced_accuracy, macro_f1
from neurophm.evaluation.hypotheses import LEAST_INSTANTS
from neurophm.evaluation.results import (
    Counts,
    Missing,
    Query,
    Results,
    Scored,
    Values,
    benches,
    companion,
    same_instants,
)
from neurophm.evaluation.statistics import compare, percentiles, rate, resampled, share_interval

_ERRORS = ("mae_256", "rmse_256", "mae_all")  # in minutes: a comparison says which share of them goes away
_ORDER = {"c_index_age": ("ordered_age", "pairs_age"), "c_index_alarm": ("ordered_alarm", "pairs_alarm")}
_OF_COUNTS = {"macro_f1": macro_f1, "balanced_accuracy": balanced_accuracy}
_TALLIES = {"bound_kept": "bound_broken", "undetected": "undetected", "no_warning": "instants_256"}

_MINUTES = (*_ERRORS, "width_256", "horizon", "lead_minutes", "delay_last_exit", "delay_two_segments")
_DIGITS = dict.fromkeys(_MINUTES, 1) | {"step_ms": 1, "parameters": 0, "gpu_mib": 0, "false_alarms_per_hour": 4}


class Cell(NamedTuple):
    query: Query  # its metric may also be one of those that are computed here, such as macro_f1
    against: Query | None = None  # what it is compared with
    bearing: str | None = None  # only this one, instead of the mean of all of them
    show: Literal["interval", "value", "seeds"] = "interval"
    digits: int | None = None


class _IncompleteError(Exception):
    """Part of what a cell needs was not measured. The message is for the page."""


class _Statistic(NamedTuple):
    """Something that can be computed again with other bearings."""

    bearings: tuple[str, ...]
    of: Callable[[Double], Double]  # [samples, bearings] how many times each one counts -> [samples, seeds]
    scored: Scored


class Reader:
    """Reads the cells of one table. All of its methods have to be scored at the same instants."""

    def __init__(self, results: Results) -> None:
        self._results = results
        self._seen: defaultdict[str, dict[str, Scored]] = defaultdict(dict)  # by setting and method

    def text(self, cell: Cell) -> str:
        """What the page shows, or what is missing to be able to show it."""
        metric, whole = cell.query.metric, cell.bearing is None
        if cell.against and (metric == "cka" or (whole and metric in {*_TALLIES, "false_alarms_per_hour"})):
            raise UserError(f"{metric} is not compared in a cell: give {cell.against.method} one of its own")
        try:
            if metric == "cka":
                return self._between_seeds(cell)
            if whole and metric in _TALLIES:
                return self._tally(cell)
            if whole and metric == "false_alarms_per_hour":
                return self._false_alarms(cell)
            if whole and metric in _ERRORS and cell.against:
                return self._reduction(cell.query, cell.against)
            return self._mean(cell)
        except _IncompleteError as gap:
            return str(gap)

    def _mean(self, cell: Cell) -> str:
        """Over the bearings, or the metric of all their records together. One for each seed, and then their mean."""
        mine, theirs = self._statistic(cell.query), self._statistic(cell.against) if cell.against else None
        if theirs:
            same_instants(mine.scored, theirs.scored, f"{cell.query.method} and what it is compared with")
            if mine.bearings != theirs.bearings:
                raise UserError(f"{cell.query.metric} cannot be compared: each side has it in other bearings")

        def of(times: Double) -> Double:
            return mine.of(times) - (theirs.of(times).mean(axis=1, keepdims=True) if theirs else 0.0)

        write = _writer(cell, "+" if theirs else "")
        chosen = np.array([[cell.bearing in {None, bearing} for bearing in mine.bearings]], dtype=np.float64)
        if not chosen.any():
            return "—"  # such as the lead over a failure that never came
        seeds = of(chosen)[0]
        value = write(float(seeds.mean()))
        if cell.show == "seeds" and len(seeds) > 1:
            return f"{value} ± {write(float(seeds.std(ddof=1)))} ({'; '.join(map(write, seeds.tolist()))})"
        if cell.show != "interval":
            return value
        if chosen.sum() > 1:
            sample = of(resampled(benches(mine.bearings), seed=0, times=2000)).mean(axis=1)
            return f"{value} {_interval(percentiles(sample[np.isfinite(sample)]), write)}"
        limits = None if theirs else self._limits(cell.query)
        return f"{value} {_interval(limits, write)}" if limits else value

    def _limits(self, query: Query) -> tuple[float, float] | None:
        """The interval that came with a metric because it takes every answer to compute it, such as the PR-AUC.

        Only if it is of one split: the mean of several limits is not a limit.
        """
        low, high = (self._results.find(query._replace(metric=f"{query.metric}_{side}")) for side in ("low", "high"))
        if isinstance(low, Missing) or isinstance(high, Missing) or len(low.scored) != 1:
            return None
        return float(low.means()[0]), float(high.means()[0])

    def _statistic(self, query: Query) -> _Statistic:
        metric = query.metric
        if metric in _OF_COUNTS or metric.startswith("answered_"):
            return self._of_records(query)
        if metric in _ORDER:
            ordered, pairs = (self._find(query, name) for name in _ORDER[metric])
            count = dict(zip(pairs.bearings, np.nan_to_num(pairs.means()).tolist(), strict=True))
            scored = {(_ORDER[metric][1], "", bearing): own for bearing, own in count.items()}
            self._same(query, scored)
            return _ratio(pairs.bearings, np.nan_to_num(ordered.by_seed()), np.nan_to_num(pairs.by_seed()), scored)
        values = self._find(query, metric)
        kept = np.isfinite(values.means())
        if companion(metric) == "instants_256":
            kept &= values.enough(LEAST_INSTANTS)
        names = tuple(bearing for bearing, keep in zip(values.bearings, kept.tolist(), strict=True) if keep)
        own = values.by_seed()[kept]
        return _ratio(names, np.nan_to_num(own), np.isfinite(own).astype(np.float64), values.scored)

    def _of_records(self, query: Query) -> _Statistic:
        """Of all the records together. In a bench with bearings of one class each, there is no metric of a bearing."""
        counts = self._known(query, self._results.counts(query))
        name = query.metric.removeprefix("answered_")
        score = _OF_COUNTS.get(query.metric)
        if score is None and name not in counts.classes:
            raise UserError(f"{query.method} has no class called {name}; there are {', '.join(counts.classes)}")

        def of(times: Double) -> Double:
            added = np.tensordot(times, counts.cube, axes=1)  # [samples, seed, label order, real, answered]
            shares = score(added) if score else added[..., counts.classes.index(name)].sum(-1) / added.sum((-2, -1))
            return shares.mean(axis=-1)

        return _Statistic(counts.bearings, of, counts.scored)

    def _reduction(self, query: Query, against: Query) -> str:
        """The same as in the hypotheses: which part of the error goes away in a typical bearing."""
        mine, theirs = self._find(query, query.metric), self._find(against, query.metric)
        same_instants(mine.scored, theirs.scored, f"{query.method} and what it is compared with")
        kept = mine.enough(LEAST_INSTANTS)
        found = compare(mine.means()[kept], theirs.means()[kept], benches(mine.bearings)[kept])
        return f"{percentage(found.value)} {_interval((found.low, found.high), percentage)}"

    def _tally(self, cell: Cell) -> str:
        """In how many bearings it happened, as the mean of the seeds, and what that says of any other bearing."""
        metric = cell.query.metric
        values = self._find(cell.query, _TALLIES[metric]).means()
        if metric == "no_warning":
            return f"{int((values < LEAST_INSTANTS).sum())} de {len(values)}"
        happened = values[np.isfinite(values)]
        hits = float((1 - happened if metric == "bound_kept" else happened).sum())
        value = f"{number(hits, 0 if hits.is_integer() else 1)} de {len(happened)}"
        if cell.show == "value":
            return value
        return f"{value} {_interval(share_interval(hits, len(happened)), percentage)}"

    def _false_alarms(self, cell: Cell) -> str:
        alarms, hours = (float(self._find(cell.query, name).means().sum()) for name in ("episodes", "healthy_hours"))
        found = rate(alarms, hours)
        write = _writer(cell)
        return write(found.value) + (f" {_interval((found.low, found.high), write)}" if cell.show == "interval" else "")

    def _between_seeds(self, cell: Cell) -> str:
        """The mean of all the pairs of seeds, with the lowest and the highest. Each pair is a setting of its own."""
        values, write = self._results.every(cell.query), _writer(cell)
        if not values:
            raise self._nothing(cell.query)
        return f"{write(float(np.mean(values)))} (de {write(min(values))} a {write(max(values))})"

    def _find(self, query: Query, metric: str) -> Values:
        query = query._replace(metric=metric)
        return self._known(query, self._results.find(query))

    def _known[Found: (Values, Counts)](self, query: Query, found: Found | Missing) -> Found:
        if isinstance(found, Missing):
            raise _IncompleteError(found.text()) if found.started else self._nothing(query)
        self._same(query, found.scored)
        return found

    def _nothing(self, query: Query) -> UserError:
        """Its runs are finished, so what nobody measured is a mistake of whoever wrote the table."""
        there = self._results.places(query.method, query.metric)
        asked = f"{', '.join(query.splits)} with {query.labels} labels and setting '{query.setting}'"
        known = f"it is in {'; '.join(there)}" if there else f"it has {', '.join(self._results.metrics(query.method))}"
        return UserError(f"{query.method} has no {query.metric} in {asked}; {known}")

    def _same(self, query: Query, scored: Scored) -> None:
        seen = self._seen[query.setting]
        for method, others in seen.items():
            same_instants(others, scored, f"{method} and {query.method}")
        seen[query.method] = {**seen.get(query.method, {}), **scored}


def _ratio(bearings: tuple[str, ...], parts: Double, wholes: Double, scored: Scored) -> _Statistic:
    """[bearing, seed] All the parts over all the wholes. A mean is that with ones below."""

    def of(times: Double) -> Double:
        below = times @ wholes
        return np.divide(times @ parts, below, out=np.full(below.shape, np.nan), where=below > 0)

    return _Statistic(bearings, of, scored)


def number(value: float, digits: int, sign: Literal["", "+"] = "") -> str:
    """With a comma and a minus sign that is not a hyphen."""
    rounded = round(value, digits) + 0.0  # -0.0 has a sign
    return f"{rounded:{sign}.{digits}f}".replace(".", ",").replace("-", "\N{MINUS SIGN}")


def percentage(value: float) -> str:
    return f"{number(100 * value, 0)} %"


def _writer(cell: Cell, sign: Literal["", "+"] = "") -> Callable[[float], str]:
    digits = _DIGITS.get(cell.query.metric, 2) if cell.digits is None else cell.digits
    return lambda value: number(value, digits, sign)


def _interval(limits: tuple[float, float], write: Callable[[float], str]) -> str:
    return f"[{write(limits[0])}; {write(limits[1])}]"
