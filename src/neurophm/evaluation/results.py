"""What was measured, what should have been and what is missing. The hypotheses and the tables are made with this."""

import re
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import Literal, NamedTuple

import numpy as np

from neurophm.contracts.arrays import Double, Flags, Index
from neurophm.contracts.runs import Measure
from neurophm.contracts.splits import Fold, Splits

type Labels = int | Literal["all"]
type Scored = Mapping[tuple[str, str, str], float]  # how many "instants_256", or hours, by split and bearing
type _Key = tuple[str, int, int]  # bearing, seed and label order

# What a bearing may lack, and what is always written of a bearing that was scored: in how many instants, or hours
_LIFE = (
    *("mae_256", "mae_log_256", "rmse_256", "mae_all", "quantile_loss_256", "width_256", "horizon", "alpha_lambda"),
    *("pairs_age", "ordered_age", "pairs_alarm", "ordered_alarm"),
)
_BOUND = ("bound_broken", "bound_held", "usable_life")
_WARNING = ("lead_minutes", "delay_last_exit", "delay_two_segments", "undetected", "episodes", "alarm_hours")
_SCORED = (
    dict.fromkeys(_LIFE, "instants_256")
    | dict.fromkeys(_BOUND, "bound_instants")
    | dict.fromkeys(_WARNING, "healthy_hours")
)
_PROBES = ("identity", "state_auroc")  # they score all the bearings of a bench, and not only those of the test side
_COUNT = re.compile(r"count_(.+)_as_(.+)")


class Query(NamedTuple):
    """Which lines of measures.csv."""

    method: str
    metric: str
    splits: tuple[str, ...]  # a task stands for all of its folds
    labels: Labels = 0
    setting: str = ""
    seeds: tuple[int, ...] = (0,)


class Values(NamedTuple):
    """One metric of one method, averaged over the splits that score each bearing."""

    bearings: tuple[str, ...]  # "*" alone, if the metric belongs to the whole test side
    cube: Double  # [bearing, seed, label order], NaN where there is none, such as the error of one without an alarm
    scored: Scored

    def by_seed(self) -> Double:
        """[bearing, seed] Over its label orders."""
        return _mean(self.cube)

    def means(self) -> Double:
        """[bearing] Over its label orders and its seeds."""
        return _mean(self.by_seed())

    def enough(self, least: float) -> Flags:
        """[bearing] Whether it was scored in at least that many instants, or hours."""
        few = {bearing for (_, _, bearing), count in self.scored.items() if count < least}
        return np.array([bearing not in few for bearing in self.bearings])


class Counts(NamedTuple):
    """Records of each bearing by their real class and the one that they got, added up over the splits."""

    bearings: tuple[str, ...]
    classes: tuple[str, ...]
    cube: Double  # [bearing, seed, label order, real, answered]
    scored: Scored


class Missing(NamedTuple):
    """Measures that should be there and are not. An average of the rest would look like the whole."""

    gaps: tuple[tuple[str, str, str], ...]  # method, what it lacks and split
    started: bool  # some of it has been measured

    def and_also(self, other: "Missing") -> "Missing":
        return Missing((*self.gaps, *other.gaps), self.started or other.started)

    def text(self) -> str:
        """For the page: «falta la semilla 3 de scratch en xjtu-life/group-1 y en otras 5 particiones»."""
        splits: defaultdict[str, list[str]] = defaultdict(list)
        for method, what, split in self.gaps:
            splits[f"{what} de {method}" if what else f"falta {method}"].append(split)
        lines: list[str] = []
        for what, (first, *others) in splits.items():
            rest = (
                f" y en otras {len(others)} particiones"
                if len(others) > 1
                else "".join(f" y {name}" for name in others)
            )
            lines.append(f"{what} en {first}{rest}")
        return "; ".join(lines)


class Results:
    def __init__(self, measures: Iterable[Measure], splits: Splits) -> None:
        self._folds = {f"{task}/{fold.name}": fold for task, folds in splits.tasks.items() for fold in folds}
        self._found: defaultdict[tuple[str, str, str, int, str], dict[_Key, float]] = defaultdict(dict)
        for row in measures:
            place = self._found[row.method, row.metric, row.setting, row.labels, row.split]
            place[row.bearing, row.seed, row.draw] = row.value

    def metrics(self, method: str) -> list[str]:
        """The names of what there is of a method: none, if nobody has measured it."""
        return sorted({metric for name, metric, *_ in self._found if name == method})

    def places(self, method: str, metric: str) -> list[str]:
        """Where a metric was measured, to explain to somebody why it was not found."""
        return sorted(
            {
                f"{split.split('/')[0]} with {labels} labels and setting '{setting}'"
                for name, known, setting, labels, split in self._found
                if (name, known) == (method, metric)
            }
        )

    def every(self, query: Query) -> list[float]:
        """The values of a metric in some splits, whatever their seed, their labels or their setting."""
        return [
            value
            for (method, metric, _, _, split), there in self._found.items()
            if (method, metric) == (query.method, query.metric)
            and any(name in {split, split.split("/")[0]} for name in query.splits)
            for value in there.values()
        ]

    def find(self, query: Query) -> Values | Missing:
        """Every bearing with every seed and every label order, or what is missing for that."""
        always = companion(query.metric)
        values: defaultdict[_Key, list[float]] = defaultdict(list)
        scored: dict[tuple[str, str, str], float] = {}
        gaps, started, orders = list[tuple[str, str, str]](), False, 1
        for split, labels, bearings, draws in self._asked(query):
            there = self._place(query, always or query.metric, labels, split)
            asked = [(bearing, seed, draw) for bearing in bearings for seed in query.seeds for draw in draws]
            lost = [key for key in asked if key not in there]
            started, orders = started or len(lost) < len(asked), max(orders, len(draws))
            if lost or not asked:
                gaps.append((query.method, _lacks(lost, asked), split))
                continue
            own = self._place(query, query.metric, labels, split)
            for key in asked:
                if key in own:
                    values[key].append(own[key])
            if always:
                scored |= {(always, split, bearing): there[bearing, seed, draw] for bearing, seed, draw in asked}
        if gaps:
            return Missing(tuple(gaps), started)
        names = sorted({bearing for bearing, _, _ in values} | {bearing for _, _, bearing in scored})
        cube = np.full((len(names), len(query.seeds), orders), np.nan)
        for (bearing, seed, draw), each in values.items():
            cube[names.index(bearing), query.seeds.index(seed), draw] = np.mean(each)
        return Values(tuple(names), cube, scored)

    def counts(self, query: Query) -> Counts | Missing:
        """What `fault_scores` wrote, whatever the metric of the query. A pair of classes that is not there is zero."""
        query = query._replace(metric="log_loss")  # the one that every scored bearing has
        there = self.find(query)
        if isinstance(there, Missing):
            return there
        pairs = {name: found.groups() for name in self.metrics(query.method) if (found := _COUNT.fullmatch(name))}
        classes = sorted({name for pair in pairs.values() for name in pair})
        cube = np.zeros((*there.cube.shape, len(classes), len(classes)))
        scored: dict[tuple[str, str, str], float] = {}
        for split, labels, bearings, draws in self._asked(query):
            for name, (real, answered) in pairs.items():
                for (bearing, seed, draw), count in self._place(query, name, labels, split).items():
                    if bearing in bearings and seed in query.seeds and draw in draws:
                        at = there.bearings.index(bearing), query.seeds.index(seed), draw
                        cube[(*at, classes.index(real), classes.index(answered))] += count
                        if (seed, draw) == (query.seeds[0], 0):  # they are as many with the others
                            scored["records", split, bearing] = scored.get(("records", split, bearing), 0.0) + count
        return Counts(there.bearings, tuple(classes), cube, scored)

    def _place(self, query: Query, metric: str, labels: int, split: str) -> dict[_Key, float]:
        return self._found.get((query.method, metric, query.setting, labels, split), {})

    def _asked(self, query: Query) -> Iterator[tuple[str, int, Sequence[str], range]]:
        """Each split, with how many labels it has there, the bearings that it scores and its label orders."""
        for name in query.splits:
            folds = {split: fold for split, fold in self._folds.items() if name in (split, split.split("/")[0])}
            for split, fold in folds.items():
                labels, orders = _labels(fold, query.labels)
                whole = (*fold.train, *fold.validation, *fold.test) if query.metric in _PROBES else fold.test
                belongs = {bearing for bearing, _, _ in self._place(query, query.metric, labels, split)}
                yield split, labels, ("*",) if belongs == {"*"} else whole, range(orders)
            if not folds:  # it is not in protocol/splits.toml, so each method has to have what the others have
                yield self._as_the_others(query, name)

    def _as_the_others(self, query: Query, split: str) -> tuple[str, int, Sequence[str], range]:
        if query.labels == "all":
            raise ValueError(f"{split} is not in protocol/splits.toml: say how many labels it has")
        metric = companion(query.metric) or query.metric
        keys = [
            key
            for (_, name, _, labels, place), there in self._found.items()
            if (name, labels, place) == (metric, query.labels, split)
            for key in there
        ]
        return (
            split,
            query.labels,
            sorted({key[0] for key in keys}),
            range(max((key[2] for key in keys), default=0) + 1),
        )


def benches(bearings: Iterable[str]) -> Index:
    """[bearing] Each dataset is a bench, and a new sample of bearings keeps how many each one has."""
    return np.unique([bearing.split("/")[0] for bearing in bearings], return_inverse=True)[1]


def same_instants(one: Scored, other: Scored, who: str) -> None:
    """Two methods can only be compared where both of them answered."""
    for (what, split, bearing), count in one.items():
        theirs = other.get((what, split, bearing), count)
        if not np.isclose(count, theirs):
            raise ValueError(f"{who} are scored in other instants in {bearing}, {split}: {count:g} and {theirs:g}")


def companion(metric: str) -> str | None:
    """What is always written of a bearing that was scored, if it may lack this metric."""
    if metric.startswith("pr_auc_"):
        return "positives_" + metric.removeprefix("pr_auc_").removesuffix("_low").removesuffix("_high")
    return _SCORED.get(metric)


def _labels(fold: Fold, labels: Labels) -> tuple[int, int]:
    """How many labels, and how many label orders: a single one if everything has its label, or nothing."""
    candidates = fold.adaptation or fold.train
    # A model of HUST comes whole, with its healthy bearing and the broken ones
    units = len({name.split("-")[0] if name.startswith("hust/") else name for name in candidates})
    count = units if labels == "all" else labels
    return count, len(fold.label_orders) if 0 < count < units else 1


def _lacks(lost: Sequence[_Key], asked: Sequence[_Key]) -> str:
    if len(lost) == len(asked):
        return ""
    seeds = sorted({seed for _, seed, _ in lost})
    if len(lost) == sum(seed in seeds for _, seed, _ in asked):
        return (
            f"falta la semilla {seeds[0]}" if len(seeds) == 1 else f"faltan las semillas {', '.join(map(str, seeds))}"
        )
    return f"faltan medidas de {', '.join(sorted({bearing for bearing, _, _ in lost}))}"


def _mean(values: Double) -> Double:
    """Over the last axis, of the ones that there are."""
    known = np.isfinite(values)
    count = known.sum(axis=-1)
    return np.divide(
        np.where(known, values, 0.0).sum(axis=-1), count, out=np.full(count.shape, np.nan), where=count > 0
    )
