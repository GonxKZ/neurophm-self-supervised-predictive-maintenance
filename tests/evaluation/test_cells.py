"""Every kind of cell that a table can have, with measures whose answer is known."""

from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np
import pytest

from neurophm.config import UserError, read_toml
from neurophm.contracts.runs import Measure
from neurophm.contracts.splits import Splits
from neurophm.evaluation.cells import Cell, Reader, number, percentage
from neurophm.evaluation.results import Query, Results
from neurophm.evaluation.statistics import compare, rate, share_interval

SPLITS = read_toml(Path(__file__).parents[2] / "protocol" / "splits.toml", Splits)
FEMTO = next(iter(SPLITS.tasks["femto-life"])).test  # eleven bearings, scored by one split
SPLIT = "femto-life/official"
MINUS = "\N{MINUS SIGN}"  # not a hyphen

type Values = Mapping[str, Callable[[int], float]]


def measured(method: str, values: Values, seeds: int = 1, setting: str = "") -> list[Measure]:
    """One value per bearing, from its place in the list. Each seed adds a tenth to what is not a count."""
    counts = ("instants_256", "healthy_hours", "episodes", "bound_instants", "pairs_age")
    return [
        Measure(method, seed, SPLIT, bearing, metric, value(at) + (0 if metric in counts else seed / 10), 0, 0, setting)
        for seed in range(seeds)
        for at, bearing in enumerate(FEMTO)
        for metric, value in values.items()
        if np.isfinite(value(at))
    ]


def ask(metric: str, method: str = "network", seeds: int = 1, setting: str = "") -> Query:
    return Query(method, metric, ("femto-life",), 0, setting, tuple(range(seeds)))


def text(rows: list[Measure], cell: Cell) -> str:
    return Reader(Results(rows, SPLITS)).text(cell)


LIFE: Values = {
    "instants_256": lambda at: 2 if at < 3 else 50,  # the first three gave no warning
    "mae_256": lambda at: 1000 if at < 3 else 10 + at,
    "mae_log_256": lambda _: 0.5,
}


def test_an_error_is_the_mean_of_the_bearings_that_gave_a_warning() -> None:
    found = text(measured("network", LIFE), Cell(ask("mae_256")))
    assert found.startswith("16,5 [")
    low, high = (float(limit.replace(",", ".")) for limit in found[6:-1].split("; "))
    assert 14 < low < 16
    assert 17 < high < 19
    assert text(measured("network", LIFE), Cell(ask("mae_256"), show="value")) == "16,5"
    assert text(measured("network", LIFE), Cell(ask("mae_256"), show="value", digits=0)) == "16"
    assert text(measured("network", LIFE), Cell(ask("no_warning"))) == "3 de 11"


def test_the_loose_seeds_go_with_their_deviation() -> None:
    rows = measured("network", LIFE, seeds=3)
    assert text(rows, Cell(ask("mae_256", seeds=3), show="seeds")) == "16,6 ± 0,1 (16,5; 16,6; 16,7)"
    assert text(measured("network", LIFE), Cell(ask("mae_256"), show="seeds")) == "16,5"


def test_a_comparison_of_errors_is_the_reduction_of_the_hypotheses() -> None:
    better: Values = {**LIFE, "mae_256": lambda at: (10 + at) * (0.5 + 0.04 * at)}
    rows = [*measured("line", LIFE), *measured("network", better)]
    line, network = (np.array([value(at) for at in range(3, 11)]) for value in (LIFE["mae_256"], better["mae_256"]))
    expected = compare(network, line, np.zeros(8, dtype=np.int64))
    found = text(rows, Cell(ask("mae_256"), against=ask("mae_256", "line")))
    assert found == f"{expected.value:.0%} [{expected.low:.0%}; {expected.high:.0%}]".replace("%", " %")


def test_any_other_comparison_is_a_difference_with_its_sign() -> None:
    rows = [*measured("network", LIFE), *measured("line", {**LIFE, "mae_log_256": lambda _: 0.8})]
    assert text(rows, Cell(ask("mae_log_256"), against=ask("mae_log_256", "line"))) == "~0,30 [~0,30; ~0,30]".replace(
        "~", MINUS
    )
    kept = measured("network", {**LIFE, "mae_log_256": lambda _: 0.7}, setting="start=kept")
    against = ask("mae_log_256", setting="start=kept")
    assert text([*rows, *kept], Cell(ask("mae_log_256"), against=against, digits=1)) == "~0,2 [~0,2; ~0,2]".replace(
        "~", MINUS
    )


def test_one_bearing_goes_without_an_interval() -> None:
    assert text(measured("network", LIFE), Cell(ask("mae_256"), bearing=FEMTO[4])) == "14,0"
    assert text(measured("network", LIFE), Cell(ask("mae_256"), bearing=FEMTO[0])) == "—"


def test_what_happens_or_not_is_told_as_a_count() -> None:
    nan = float("nan")
    values: Values = {
        "bound_instants": lambda at: 0 if at < 6 else 40,
        "bound_broken": lambda at: nan if at < 6 else float(at == 10),
    }
    low, high = share_interval(4, 5)
    assert text(measured("network", values), Cell(ask("bound_kept"))) == f"4 de 5 [{low:.0%}; {high:.0%}]".replace(
        "%", " %"
    )
    assert text(measured("network", values), Cell(ask("bound_kept"), show="value")) == "4 de 5"
    warned: Values = {"healthy_hours": lambda _: 5, "undetected": lambda at: float(at < 2)}
    rows = [
        row._replace(value=1.0) if row.seed == 1 and row.bearing == FEMTO[5] else row
        for row in measured("network", warned)
    ]
    other = [
        row._replace(seed=1, value=float(FEMTO.index(row.bearing) < 3) if row.metric == "undetected" else 5)
        for row in rows
    ]
    assert text([*rows, *other], Cell(ask("undetected", seeds=2), show="value")) == "2,5 de 11"


def test_false_alarms_are_counted_over_all_the_healthy_hours() -> None:
    values: Values = {"healthy_hours": lambda _: 10, "episodes": lambda at: float(at < 2)}
    found = rate(2, 110)
    expected = f"{found.value:.4f} [{found.low:.4f}; {found.high:.4f}]".replace(".", ",")
    assert text(measured("network", values), Cell(ask("false_alarms_per_hour"))) == expected
    assert text(measured("network", values), Cell(ask("false_alarms_per_hour"), show="value")) == "0,0182"


def test_the_hours_of_a_bearing_that_two_tasks_score_count_once() -> None:
    rows = [
        Measure("network", 0, f"{task}/{fold.name}", bearing, metric, value)
        for task in ("xjtu-life", "xjtu-condition")
        for fold in SPLITS.tasks[task]
        for bearing in fold.test
        for metric, value in (("healthy_hours", 4.0), ("episodes", 1.0))
    ]
    once = ask("false_alarms_per_hour")._replace(splits=("xjtu-life",))
    both = once._replace(splits=("xjtu-life", "xjtu-condition"))
    assert text(rows, Cell(once)) == text(rows, Cell(both))
    assert text(rows, Cell(once, show="value")) == "0,2500"


def test_the_c_index_counts_every_pair_once() -> None:
    values: Values = {**LIFE, "pairs_age": lambda at: 10 if at else 90, "ordered_age": lambda at: 5 if at else 90}
    assert text(measured("network", values), Cell(ask("c_index_age"), show="value")) == number((90 + 50) / 190, 2)


def test_a_classification_is_scored_with_all_the_records_together() -> None:
    """Each bearing has a single class: its own Macro-F1 would say nothing."""
    values: Values = {
        "log_loss": lambda _: 0.1,
        "count_inner_as_inner": lambda at: 8 if at < 5 else float("nan"),
        "count_inner_as_outer": lambda at: 2 if at < 5 else float("nan"),
        "count_outer_as_outer": lambda at: float("nan") if at < 5 else 10,
    }
    rows = [
        row._replace(value=round(row.value)) if row.metric != "log_loss" else row for row in measured("network", values)
    ]
    inner, outer = 2 * 40 / (50 + 40), 2 * 60 / (60 + 70)
    assert text(rows, Cell(ask("macro_f1"), show="value")) == number((inner + outer) / 2, 2)
    assert text(rows, Cell(ask("balanced_accuracy"), show="value")) == number((0.8 + 1) / 2, 2)
    assert text(rows, Cell(ask("answered_outer"), bearing=FEMTO[0])) == "0,20"
    assert text(rows, Cell(ask("macro_f1"))).startswith("0,91 [")
    with pytest.raises(UserError, match="network has no class called cage; there are inner, outer"):
        text(rows, Cell(ask("answered_cage")))


@pytest.mark.parametrize("metric", ["cka", "bound_kept", "undetected", "no_warning", "false_alarms_per_hour"])
def test_what_is_told_as_a_count_or_a_range_is_not_compared_in_silence(metric: str) -> None:
    with pytest.raises(UserError, match=f"{metric} is not compared in a cell: give line one of its own"):
        text(measured("network", LIFE), Cell(ask(metric), against=ask(metric, "line")))


def whole(metric: str, value: float, seed: int = 0, setting: str = "", split: str = SPLIT) -> Measure:
    return Measure("network", seed, split, "*", metric, value, 0, 0, setting)


def test_the_pr_auc_brings_its_own_interval_and_only_with_one_split() -> None:
    limits = {"pr_auc_worn": 0.8, "pr_auc_worn_low": 0.7, "pr_auc_worn_high": 0.9, "positives_worn": 0.1}
    rows = [whole(metric, value) for metric, value in limits.items()]
    assert text(rows, Cell(ask("pr_auc_worn"))) == "0,80 [0,70; 0,90]"
    other = [whole(metric, value, split="xjtu-life/group-1") for metric, value in limits.items()]
    both = ask("pr_auc_worn")._replace(splits=("femto-life", "xjtu-life/group-1"))
    assert text([*rows, *other], Cell(both)) == "0,80"
    assert text([whole("parameters", 1234)], Cell(ask("parameters"))) == "1234"


def test_the_similarity_between_seeds_is_the_one_of_all_the_pairs() -> None:
    rows = [whole("cka", value, setting=f"seeds={pair}") for pair, value in (("0-1", 0.6), ("0-2", 0.9), ("1-2", 0.75))]
    assert text(rows, Cell(ask("cka"))) == "0,75 (de 0,60 a 0,90)"
    with pytest.raises(UserError, match="network has no cka in uored-fault"):
        text(rows, Cell(ask("cka")._replace(splits=("uored-fault",))))


def test_what_is_missing_is_said_in_the_cell() -> None:
    rows = [row for row in measured("network", LIFE, seeds=3) if row.seed != 1]
    assert text(rows, Cell(ask("mae_256", seeds=3))) == f"falta la semilla 1 de network en {SPLIT}"


def test_what_nobody_measured_is_a_mistake_in_the_table() -> None:
    rows = measured("network", LIFE)
    with pytest.raises(
        UserError, match=r"network has no mae_25 in femto-life .*; it has instants_256, mae_256, mae_log_256"
    ):
        text(rows, Cell(ask("mae_25")))
    message = r"network has no mae_256 in femto-life with 3 labels .*; it is in femto-life with 0 labels and setting ''"
    with pytest.raises(UserError, match=message):
        text(rows, Cell(ask("mae_256")._replace(labels=3)))


def test_the_methods_of_a_table_are_scored_at_the_same_instants() -> None:
    late: Values = {**LIFE, "instants_256": lambda at: 2 if at < 3 else 49}
    reader = Reader(Results([*measured("network", LIFE), *measured("line", late)], SPLITS))
    reader.text(Cell(ask("mae_256")))
    with pytest.raises(ValueError, match=f"network and line are scored in other instants in {FEMTO[3]}, .*: 50 and 49"):
        reader.text(Cell(ask("mae_256", "line")))
    changed = Results([*measured("network", LIFE), *measured("network", late, setting="missing=0.3")], SPLITS)
    reader = Reader(changed)
    reader.text(Cell(ask("mae_256")))
    reader.text(Cell(ask("mae_256", setting="missing=0.3")))  # another setting may leave other instants
    with pytest.raises(ValueError, match="network and what it is compared with are scored in other instants"):
        reader.text(Cell(ask("mae_256"), against=ask("mae_256", setting="missing=0.3")))


def test_numbers_are_written_as_in_spanish() -> None:
    assert [number(value, 1) for value in (3.14, -2.0, -0.01, 12345.0)] == ["3,1", f"{MINUS}2,0", "0,0", "12345,0"]
    assert (number(0.2, 2, "+"), percentage(0.283), percentage(-0.01)) == ("+0,20", "28 %", f"{MINUS}1 %")
