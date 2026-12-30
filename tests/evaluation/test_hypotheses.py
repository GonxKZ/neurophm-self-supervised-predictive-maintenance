"""Invented measures that give each of the ten hypotheses its three answers."""

from collections.abc import Callable, Iterable, Iterator, Sequence
from pathlib import Path

import numpy as np
import pytest

from neurophm.config import read_toml
from neurophm.contracts.runs import Measure
from neurophm.contracts.splits import Fold, Splits
from neurophm.evaluation.hypotheses import HYPOTHESES, LIFE, TRANSFER, Verdict, decide
from neurophm.evaluation.statistics import holm

SPLITS = read_toml(Path(__file__).parents[2] / "protocol" / "splits.toml", Splits)
NAMES = [hypothesis.name for hypothesis in HYPOTHESES]
SILENT = {"xjtu-sy/1_4", "femto/2_4", "femto/2_6", "femto/2_7"}  # the alarm leaves no margin, or never fires
LATE = {"xjtu-sy/1_5", "xjtu-sy/2_4", "xjtu-sy/3_3", "femto/1_5", "femto/1_7", "femto/3_3"}  # less than half an hour
NAN = float("nan")

type Values = Callable[[str], float]


def folds(names: Sequence[str]) -> Iterator[tuple[str, Fold]]:
    for task, own in SPLITS.tasks.items():
        for fold in own:
            if {task, f"{task}/{fold.name}"} & set(names):
                yield f"{task}/{fold.name}", fold


def measured(
    method: str,
    values: dict[str, Values],
    *,
    names: Sequence[str] = LIFE,
    labels: int | None = 0,
    setting: str = "",
    seeds: int = 1,
    everyone: bool = False,
) -> list[Measure]:
    """What the experiments would write: the same for every seed and label order, and nothing where there is a NaN.

    `labels` None means all of them.
    """
    rows: list[Measure] = []
    for split, fold in folds(names):
        candidates = len(fold.adaptation or fold.train)
        count = candidates if labels is None else labels
        orders = len(fold.label_orders) if 0 < count < candidates else 1
        for bearing in (*fold.train, *fold.validation, *fold.test) if everyone else fold.test:
            known = {metric: value(bearing) for metric, value in values.items() if np.isfinite(value(bearing))}
            rows += [
                Measure(method, seed, split, bearing, metric, value, count, draw, setting)
                for metric, value in known.items()
                for seed in range(seeds)
                for draw in range(orders)
            ]
    return rows


def spread(bearing: str) -> float:
    """Between -1 and 1, different in each bearing and always the same."""
    return float(np.random.default_rng(list(bearing.encode())).uniform(-1, 1))


def instants(bearing: str) -> float:
    return 0 if bearing in SILENT else 80


def errors(factor: float, noise: float) -> dict[str, Values]:
    """Errors in minutes, `factor` times those of the reference and more or less in each bearing with a warning."""
    return {
        "mae_256": lambda b: 40 * factor * np.exp(noise * spread(b)) if instants(b) else NAN,
        "instants_256": instants,
    }


def less_error(name: str, factor: float, noise: float) -> list[Measure]:
    """The two sides of each hypothesis that compares errors."""
    method, reference = errors(factor, noise), errors(1, 0)
    match name:
        case "H2":
            return [
                *measured("latent_forecast", method, labels=2, seeds=3),
                *measured("masked_autoencoder", reference, labels=2, seeds=3),
            ]
        case "H3":
            return [
                *measured("masked_autoencoder", method, labels=2, seeds=3),
                *measured("scratch", reference, labels=2, seeds=3),
            ]
        case "H4":
            return [
                *measured("chosen_network", method, labels=None, seeds=3),
                *measured("rms_line", reference, labels=None),
            ]
        case "H5":
            return [
                *measured("scratch", method, labels=None, seeds=3),
                *measured("scratch", reference, labels=None, seeds=3, setting="without=level"),
            ]
        case _:
            return [
                *measured("masked_autoencoder", method, labels=2, seeds=3, names=TRANSFER),
                *measured("scratch", reference, labels=2, seeds=3, names=TRANSFER, setting="source=none"),
            ]


def probes(name: str, identity: float, state: float, noise: float) -> list[Measure]:
    """How much more the first representation tells of the bearing, and of its wear, than the second one."""
    first: dict[str, Values] = {
        "identity": lambda b: 0.5 + identity + noise * spread(b),
        "state_auroc": lambda b: 0.8 + state + noise * spread(b + "!"),
    }
    second: dict[str, Values] = {"identity": lambda _: 0.5, "state_auroc": lambda _: 0.8}
    if name == "H1":
        names, setting = ("xjtu-life/group-1", "femto-life"), "start=kept"
        return [
            *measured("latent_forecast", first, names=names, setting=setting, seeds=5, everyone=True),
            *measured("inputs", second, names=names, setting=setting, everyone=True),
        ]
    return [
        *measured("latent_forecast", first, seeds=5, everyone=True),
        *measured("latent_forecast_centred", second, seeds=5, everyone=True),
    ]


def bounded(xjtu: float, femto: float, noise: float = 0.05, broken: int = 0) -> list[Measure]:
    """Share of the life that the bound leaves to use in each bench, and in how many of the 16 bearings it is broken."""
    at_stake = [bearing for _, fold in folds(LIFE) for bearing in fold.test if bearing not in SILENT | LATE]
    usable = {b: (xjtu if b.startswith("xjtu") else femto) + noise * spread(b) for b in at_stake}
    values: dict[str, Values] = {
        "usable_life": lambda b: usable.get(b, NAN),
        "bound_broken": lambda b: float(b in at_stake[:broken]) if b in usable else NAN,
        "bound_instants": lambda b: 40 if b in usable else 0,
    }
    return measured("masked_autoencoder_ensemble", values, labels=None)


def warnings(gain: float, noise: float = 1.0, false: tuple[int, int] = (1, 1)) -> list[Measure]:
    """Minutes of lead over the RMS, and in how many of the 26 bearings each of the two gives a false alarm."""
    scored = [bearing for _, fold in folds(LIFE) for bearing in fold.test]

    def detector(lead: Values, bearings: int) -> dict[str, Values]:
        return {
            "lead_minutes": lead,
            "episodes": lambda b: float(b in scored[:bearings]),
            "healthy_hours": lambda _: 5,
        }

    return [
        *measured("latent_forecast", detector(lambda b: 30 + gain + noise * spread(b), false[0]), seeds=5),
        *measured("tuned_rms", detector(lambda _: 30, false[1])),
    ]


def ordered(share: float, noise: float = 0.05) -> list[Measure]:
    """Two pairs for each bearing of XJTU-SY, which are scored in groups of three, and ten for those of FEMTO."""

    def pairs(bearing: str) -> float:
        return 2 if bearing.startswith("xjtu") else 10

    values: dict[str, Values] = {
        "pairs_age": pairs,
        "ordered_age": lambda b: pairs(b) * (share + noise * spread(b)),
        "instants_256": instants,
    }
    return measured("survival_trees", values, labels=None, setting="rows=before_alarm")


CASES = {
    "H1": [probes("H1", 0.3, -0.2, 0.05), probes("H1", -0.1, -0.2, 0.05), probes("H1", 0.3, -0.01, 0.2)],
    "H6": [probes("H6", 0.3, 0.0, 0.03), probes("H6", 0.3, 0.2, 0.05), probes("H6", 0.3, 0.05, 0.2)],
    "H7": [bounded(0.6, 0.55), bounded(0.6, 0.15), bounded(0.6, 0.35, noise=0.3)],
    "H8": [warnings(20), warnings(-20), warnings(1, noise=30)],
    "H10": [ordered(0.9), ordered(0.4), ordered(0.62, noise=0.38)],
} | {
    name: [less_error(name, 0.7, 0.05), less_error(name, 0.98, 0.05), less_error(name, 0.88, 0.6)]
    for name in ("H2", "H3", "H4", "H5", "H9")
}


def verdict(name: str, measures: Iterable[Measure]) -> Verdict:
    return next(found for found in decide(measures, SPLITS) if found.name == name)


@pytest.mark.parametrize("name", NAMES)
def test_each_hypothesis_has_its_three_answers(name: str) -> None:
    for measures, outcome in zip(CASES[name], ("holds", "refuted", "inconclusive"), strict=True):
        found = {one.name: one.outcome for one in decide(measures, SPLITS)}
        half = {"H2", "H3"} if name in {"H2", "H3"} else set[str]()  # both read the masked autoencoder with two labels
        expected = {other: "incomplete" if other in half else "no data" for other in NAMES}
        assert found == expected | {name: outcome}


def test_a_life_hypothesis_pairs_the_22_bearings_with_a_warning_and_an_early_one_all_of_them() -> None:
    count = {name: verdict(name, CASES[name][0]).quantities[0].bearings for name in NAMES}
    assert count == {
        "H1": 32,
        "H2": 22,
        "H3": 22,
        "H4": 22,
        "H5": 22,
        "H6": 32,
        "H7": 11,
        "H8": 26,
        "H9": 22,
        "H10": 26,
    }
    assert [quantity.bearings for quantity in verdict("H7", CASES["H7"][0]).quantities] == [11, 5, 16]


def test_a_reduction_has_to_be_larger_than_a_tenth_and_not_only_larger_than_zero() -> None:
    small = verdict("H3", less_error("H3", 0.93, 0.02))
    (found,) = small.quantities
    assert (small.outcome, found.threshold) == ("refuted", 0.1)
    assert found.low > 0.04
    assert found.high < 0.1


def test_removing_the_level_is_told_as_the_error_that_it_adds() -> None:
    """The error without it is 1/0.8 of the one with it: a quarter more."""
    (found,) = verdict("H5", less_error("H5", 0.8, 0.0)).quantities
    assert found.value == pytest.approx(0.25, abs=0.005)  # the half minute that is added to both
    just_more, just_less = (verdict("H5", less_error("H5", 1 / rise, 0.0)).quantities[0] for rise in (1.11, 1.09))
    assert (just_more.passes, just_less.fails) == (True, True)
    assert (just_more.p, just_less.p) == (0.5**22, 1)  # to add a tenth is to take away one part of eleven


@pytest.mark.parametrize(
    ("name", "one_part_fails"),
    [("H1", probes("H1", 0.3, 0.1, 0.02)), ("H6", probes("H6", -0.1, 0.0, 0.02)), ("H7", bounded(0.2, 0.6))],
)
def test_one_part_is_enough_to_refute(name: str, one_part_fails: list[Measure]) -> None:
    found = verdict(name, one_part_fails)
    assert found.outcome == "refuted"
    assert sorted((quantity.passes, quantity.fails) for quantity in found.quantities[:2]) == [
        (False, True),
        (True, False),
    ]


def test_the_p_of_several_parts_is_the_largest() -> None:
    found = verdict("H1", probes("H1", 0.3, -0.02, 0.05))
    identity, state = (quantity.p for quantity in found.quantities)
    assert identity is not None
    assert state is not None
    assert identity < state
    assert found.p == pytest.approx(10 * state)


def test_the_coverage_of_the_bound_can_refute_and_never_confirm() -> None:
    whole = verdict("H7", bounded(0.6, 0.35, noise=0.3))  # kept in the sixteen, and that is not enough
    kept = whole.quantities[2]
    assert (kept.value, kept.p, kept.passes, whole.outcome) == (1, None, False, "inconclusive")
    assert kept.low == pytest.approx(0.794, abs=1e-3)
    assert verdict("H7", bounded(0.6, 0.55, broken=7)).outcome == "holds"
    broken = verdict("H7", bounded(0.6, 0.55, broken=8))
    assert (broken.outcome, broken.quantities[2].fails) == ("refuted", True)
    assert broken.quantities[2].high == pytest.approx(0.753, abs=1e-3)


def test_an_alarm_that_is_always_on_does_not_warn_earlier() -> None:
    """Its lead is the longest in every bearing, with one false alarm in each of the 26 instead of two in all."""
    found = verdict("H8", warnings(20, false=(26, 2)))
    assert found.quantities[0].passes
    assert found.outcome == "refuted"
    assert verdict("H8", warnings(20, false=(4, 1))).outcome == "holds"
    assert verdict("H8", warnings(20, false=(0, 0))).outcome == "holds"
    assert verdict("H8", warnings(20, false=(0, 9))).outcome == "holds"


def together(names: Sequence[str]) -> list[Measure]:
    """Several of them at once, all of them holding. H2 and H3 share a method with the same labels."""
    alone = [row for name in names if name != "H2" for row in CASES[name][0]]
    return alone if "H2" not in names else [*alone, *measured("latent_forecast", errors(0.5, 0.05), labels=2, seeds=3)]


def largest(found: Verdict) -> float:
    return max(quantity.p for quantity in found.quantities if quantity.p is not None)


def test_with_less_than_ten_p_each_one_is_corrected_as_the_smallest_would_be() -> None:
    """As when six of them have been answered and the other four are still to be measured."""
    found = decide(together(NAMES[:6]), SPLITS)
    assert [one.outcome for one in found] == ["holds"] * 6 + ["no data"] * 4
    assert [one.p for one in found[:6]] == pytest.approx([10 * largest(one) for one in found[:6]])
    assert [one.p for one in found[6:]] == [None] * 4
    weak = verdict("H8", warnings(20, noise=60))
    assert largest(weak) > 0.005
    assert weak.p == min(1, 10 * largest(weak))


def test_with_the_ten_the_correction_is_that_of_holm() -> None:
    found = decide(together(NAMES), SPLITS)
    assert [one.outcome for one in found] == ["holds"] * 10
    raw = [largest(one) for one in found]
    assert [one.p for one in found] == pytest.approx(holm(raw))
    assert max(raw) == pytest.approx(max(one.p or 0 for one in found))  # the last one is not multiplied


def test_what_is_missing_is_said_and_nothing_is_decided() -> None:
    whole = CASES["H2"][0]
    found = verdict("H2", [row for row in whole if row.method == "latent_forecast"])
    assert (found.outcome, found.quantities, found.p) == ("incomplete", (), None)
    assert found.missing == "falta masked_autoencoder en xjtu-life/group-1 y en otras 5 particiones"
    one_seed_less = [row for row in whole if (row.method, row.seed) != ("latent_forecast", 2)]
    assert verdict("H2", one_seed_less).missing == (
        "falta la semilla 2 de latent_forecast en xjtu-life/group-1 y en otras 5 particiones"
    )
    one_order_less = [row for row in whole if (row.bearing, row.draw) != ("xjtu-sy/2_3", 4)]
    assert verdict("H2", one_order_less).missing == (
        "faltan medidas de xjtu-sy/2_3 de latent_forecast en xjtu-life/group-3; "
        "faltan medidas de xjtu-sy/2_3 de masked_autoencoder en xjtu-life/group-3"
    )


def test_the_order_is_tested_in_each_bearing_against_six_pairs_out_of_ten() -> None:
    more, less = (verdict("H10", ordered(share, noise=0)).quantities[0] for share in (0.61, 0.59))
    assert (more.p, less.p) == (0.5**26, 1)
    assert (more.passes, less.fails) == (True, True)


def test_trees_that_only_answer_after_the_alarm_are_a_mistake_of_the_experiment() -> None:
    silent = [row for row in CASES["H10"][0] if row.metric == "instants_256"]
    with pytest.raises(ValueError, match="survival_trees says nothing before the alarm"):
        decide(silent, SPLITS)


def test_a_seed_that_the_protocol_does_not_name_changes_nothing() -> None:
    """Nobody can look for a better answer by adding seeds."""
    whole = CASES["H3"][0]
    better = [row._replace(seed=3, value=0.0) for row in whole if row.seed == 0 and row.metric == "mae_256"]
    assert verdict("H3", [*whole, *better]) == verdict("H3", whole)


def test_what_was_measured_in_validation_or_with_other_labels_does_not_count() -> None:
    whole = CASES["H4"][0]
    assert verdict("H4", [row._replace(setting="side=validation") for row in whole]).outcome == "no data"
    assert verdict("H4", [row._replace(labels=2) for row in whole]).outcome == "no data"


@pytest.mark.parametrize(
    ("name", "method", "metric", "bearing", "message"),
    [
        ("H4", "rms_line", "instants_256", "femto/1_3", r"chosen_network and rms_line .* femto/1_3, .*: 80 and 79"),
        (
            "H8",
            "tuned_rms",
            "healthy_hours",
            "xjtu-sy/3_1",
            "latent_forecast and tuned_rms .* xjtu-sy/3_1, .*: 5 and 4",
        ),
    ],
)
def test_two_methods_have_to_be_scored_in_the_same_instants(
    name: str, method: str, metric: str, bearing: str, message: str
) -> None:
    moved = [
        row._replace(value=row.value - 1) if row[0:1] + row[3:5] == (method, bearing, metric) else row
        for row in CASES[name][0]
    ]
    with pytest.raises(ValueError, match=message):
        decide(moved, SPLITS)
