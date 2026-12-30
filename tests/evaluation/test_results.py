"""What `Results` finds in a list of measures, and what it says when some of them are not there."""

from pathlib import Path

import numpy as np
import pytest

from neurophm.config import read_toml
from neurophm.contracts.runs import Measure
from neurophm.contracts.splits import Splits
from neurophm.evaluation.results import Counts, Missing, Query, Results, Values, same_instants

SPLITS = read_toml(Path(__file__).parents[2] / "protocol" / "splits.toml", Splits)
GROUP = "xjtu-life/group-1"  # its test side: 1_1, 2_1 and 3_1


def found(rows: list[Measure], query: Query) -> Values:
    values = Results(rows, SPLITS).find(query)
    assert isinstance(values, Values), values
    return values


def lost(rows: list[Measure], query: Query) -> str:
    values = Results(rows, SPLITS).find(query)
    assert isinstance(values, Missing), values
    return values.text()


def errors(method: str = "line", labels: int = 9, seeds: int = 1, orders: int = 1) -> list[Measure]:
    """The error is ten minutes, plus one for each seed and two for each order. 1_1 has none: it gave no warning."""
    return [
        Measure(method, seed, GROUP, f"xjtu-sy/{bearing}", metric, value, labels, draw)
        for seed in range(seeds)
        for draw in range(orders)
        for bearing, instants in (("1_1", 0), ("2_1", 80), ("3_1", 120))
        for metric, value in (("instants_256", instants), ("mae_256", 10 + seed + 2 * draw))
        if metric == "instants_256" or instants
    ]


def test_a_bearing_without_an_error_stays_in_the_list() -> None:
    values = found(errors(seeds=2), Query("line", "mae_256", ("xjtu-life/group-1",), 9, seeds=(0, 1)))
    assert values.bearings == ("xjtu-sy/1_1", "xjtu-sy/2_1", "xjtu-sy/3_1")
    np.testing.assert_array_equal(values.cube[:, :, 0], [[np.nan, np.nan], [10, 11], [10, 11]])
    np.testing.assert_array_equal(values.means(), [np.nan, 10.5, 10.5])
    assert values.scored == {
        ("instants_256", GROUP, "xjtu-sy/1_1"): 0,
        ("instants_256", GROUP, "xjtu-sy/2_1"): 80,
        ("instants_256", GROUP, "xjtu-sy/3_1"): 120,
    }
    assert values.enough(81).tolist() == [False, False, True]


def test_seeds_and_label_orders_are_averaged_before_the_bearings() -> None:
    """With two labels out of nine there are five orders."""
    query = Query("line", "mae_256", (GROUP,), 2, seeds=(0, 1))
    values = found(errors(labels=2, seeds=2, orders=5), query)
    assert values.cube.shape == (3, 2, 5)
    assert values.means()[1] == 10 + 0.5 + 2 * 2
    assert lost(errors(labels=2, seeds=2, orders=4), query) == (
        "faltan medidas de xjtu-sy/1_1, xjtu-sy/2_1, xjtu-sy/3_1 de line en xjtu-life/group-1"
    )


def test_all_the_labels_are_as_many_as_the_split_has() -> None:
    whole = found(errors(labels=9), Query("line", "mae_256", (GROUP,), "all"))
    assert whole.cube.shape == (3, 1, 1)
    assert lost(errors(labels=8, orders=5), Query("line", "mae_256", (GROUP,), "all")) == f"falta line en {GROUP}"


def test_in_hust_a_label_is_a_whole_model() -> None:
    """A model has up to seven bearings, and three of the five models are in the training side."""
    fold = next(fold for fold in SPLITS.tasks["hust-fault"] if fold.name == "model-6204")
    split = "hust-fault/model-6204"
    rows = [Measure("forest", 0, split, bearing, "log_loss", 0.1, 3) for bearing in fold.test]
    assert found(rows, Query("forest", "log_loss", (split,), "all")).bearings == tuple(sorted(fold.test))
    with_one = [row._replace(labels=1, draw=draw) for row in rows for draw in range(3)]
    assert found(with_one, Query("forest", "log_loss", (split,), 1)).cube.shape == (len(fold.test), 1, 3)


def test_what_is_missing_is_told_by_seed_by_bearing_or_as_a_whole() -> None:
    query = Query("line", "mae_256", (GROUP,), 9, seeds=(0, 1, 2, 3))
    rows = errors(seeds=4)
    assert lost([row for row in rows if row.seed != 3], query) == f"falta la semilla 3 de line en {GROUP}"
    assert lost([row for row in rows if row.seed < 2], query) == f"faltan las semillas 2, 3 de line en {GROUP}"
    without = [row for row in rows if (row.seed, row.bearing) != (1, "xjtu-sy/3_1")]
    assert lost(without, query) == f"faltan medidas de xjtu-sy/3_1 de line en {GROUP}"
    assert lost([], query) == f"falta line en {GROUP}"
    both = Query("line", "mae_256", ("xjtu-life",), 9)
    assert lost(rows, both) == "falta line en xjtu-life/group-2 y en otras 3 particiones"
    assert lost(rows, both._replace(splits=(GROUP, "femto-life"))) == "falta line en femto-life/official"


def test_the_probes_score_every_bearing_and_each_split_counts_the_same() -> None:
    fold = SPLITS.tasks["xjtu-life"][0]
    rows = [
        Measure("network", 0, f"xjtu-life/group-{group}", bearing, "identity", group / 10)
        for group in (1, 2)
        for bearing in (*fold.train, *fold.validation, *fold.test)
    ]
    values = found(rows, Query("network", "identity", ("xjtu-life/group-1", "xjtu-life/group-2")))
    assert len(values.bearings) == 15
    np.testing.assert_allclose(values.means(), 0.15)
    assert lost([row for row in rows if row.bearing in fold.test], Query("network", "identity", (GROUP,))) != ""


def test_a_metric_of_the_whole_side_has_no_bearings() -> None:
    rows = [Measure("network", seed, GROUP, "*", "parameters", 1000) for seed in (0, 1)]
    values = found(rows, Query("network", "parameters", (GROUP,), seeds=(0, 1)))
    assert (values.bearings, values.cube.shape, values.scored) == (("*",), (1, 2, 1), {})


def test_a_split_that_the_protocol_does_not_have_is_measured_by_what_the_others_did() -> None:
    """The engines of C-MAPSS are not bearings and have their own split."""
    query = Query("line", "rmse", ("cmapss/fd001",), 4)
    rows = [
        Measure(method, 0, "cmapss/fd001", f"cmapss/{engine}", "rmse", 12, 4, draw)
        for method in ("line", "network")
        for engine in (1, 2)
        for draw in range(3)
    ]
    assert found(rows, query).cube.shape == (2, 1, 3)
    assert lost([row for row in rows if (row.method, row.draw) != ("line", 2)], query) == (
        "faltan medidas de cmapss/1, cmapss/2 de line en cmapss/fd001"
    )
    with pytest.raises(ValueError, match=r"cmapss/fd001 is not in protocol/splits\.toml: say how many labels it has"):
        Results(rows, SPLITS).find(query._replace(labels="all"))


def test_the_counts_of_records_keep_the_zeros_that_nobody_writes() -> None:
    fold = SPLITS.tasks["xjtu-fault"][0]
    split = f"xjtu-fault/{fold.name}"
    rows = [Measure("forest", 0, split, bearing, "log_loss", 0.1) for bearing in fold.test]
    first, *others = fold.test
    rows += [
        Measure("forest", 0, split, first, "count_inner_race_as_inner_race", 7),
        Measure("forest", 0, split, first, "count_inner_race_as_outer_race", 3),
        *(Measure("forest", 0, split, other, "count_outer_race_as_outer_race", 10) for other in others),
    ]
    counts = Results(rows, SPLITS).counts(Query("forest", "macro_f1", (split,)))
    assert isinstance(counts, Counts)
    assert counts.classes == ("inner_race", "outer_race")
    assert counts.cube[counts.bearings.index(first), 0, 0].tolist() == [[7, 3], [0, 0]]
    assert counts.cube.sum() == 10 * len(fold.test)
    assert set(counts.scored.values()) == {10}
    assert isinstance(Results([], SPLITS).counts(Query("forest", "macro_f1", (split,))), Missing)


def test_other_instants_are_not_compared() -> None:
    query = Query("line", "mae_256", (GROUP,), 9)
    one = found(errors(), query)
    moved = [row._replace(value=79) if row.value == 80 else row for row in errors()]
    same_instants(one.scored, found(errors(), query).scored, "the same")
    with pytest.raises(ValueError, match=r"line and other are scored in other instants in xjtu-sy/2_1, .*: 80 and 79"):
        same_instants(one.scored, found(moved, query).scored, "line and other")
