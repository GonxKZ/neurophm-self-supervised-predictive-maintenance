"""The promises made about whole bearings, with numbers that can be checked by hand and with simulations."""

import math
import subprocess
import sys

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from neurophm.contracts.arrays import Double
from neurophm.uncertainty import (
    calibrate,
    conformal_quantile,
    cross_bound,
    fault_set,
    fault_threshold,
    margin,
    single_bound,
    with_prevalence,
)

LEFT = np.array([60.0, 40, 30, 20, 0])
TRUE = np.log1p(LEFT)


def test_the_margin_is_the_largest_overestimate_while_there_is_time_to_react() -> None:
    low = TRUE + np.array([-0.5, 0.2, 0.1, 3.0, 9.0])  # the last two do not count: less than 30 minutes are left
    assert margin(low, TRUE, reaction_minutes=30) == pytest.approx(0.2)
    assert margin(low, TRUE, reaction_minutes=20) == pytest.approx(3.0)


def test_a_model_that_always_falls_short_has_a_negative_margin() -> None:
    assert margin(TRUE - 0.4, TRUE, reaction_minutes=30) == pytest.approx(-0.4)


def test_rows_without_an_answer_do_not_count() -> None:
    low = TRUE + np.array([np.nan, np.nan, 0.1, 0.0, 0.0])  # the alarm fires in the third row
    assert margin(low, TRUE, reaction_minutes=30) == pytest.approx(0.1)


def test_a_bearing_that_never_had_that_time_after_its_alarm_does_not_calibrate() -> None:
    low = TRUE + np.array([np.nan, np.nan, np.nan, 0.0, 0.0])
    assert margin(low, TRUE, reaction_minutes=30) is None


def test_the_bound_is_the_value_in_its_position_among_the_corrected_ones() -> None:
    lows = np.array([[3.0, 1.0], [3.5, 5.0], [4.0, 3.0], [5.0, 4.0]])
    margins = np.array([1.0, 0.5, 2.0, 0.0])  # corrected: [2, 0], [3, 4.5], [2, 1], [5, 4]
    np.testing.assert_array_equal(cross_bound(lows, margins, 0.2), [2, 0])  # floor(0.2 x 5) = 1, the smallest
    np.testing.assert_array_equal(cross_bound(lows, margins, 0.6), [3, 4])  # floor(0.6 x 5) = 3


@pytest.mark.parametrize(
    ("bearings", "miscoverage", "position"),
    [(4, 0.2, 1), (9, 0.2, 2), (9, 0.1, 1), (19, 0.05, 1), (99, 0.29, 29)],  # 0.29 x 100 is 28.999999999999996
)
def test_the_position_is_not_lost_in_the_rounding(bearings: int, miscoverage: float, position: int) -> None:
    lows = np.arange(1.0, bearings + 1)[:, None]
    assert cross_bound(lows, np.zeros(bearings), miscoverage)[0] == position


def test_the_highest_miscoverage_takes_the_highest_value() -> None:
    lows = np.arange(1.0, 4)[:, None]
    assert cross_bound(lows, np.zeros(3), 1 - 1e-12)[0] == 3


def test_a_model_that_did_not_answer_counts_as_the_lowest() -> None:
    """Sorting leaves a NaN at the end, as if it had promised more than any other."""
    lows = np.array([[np.nan, np.nan], [3.0, np.nan], [4.0, 4.0], [5.0, 5.0]])
    np.testing.assert_array_equal(cross_bound(lows, np.zeros(4), 0.2), [-np.inf, -np.inf])
    np.testing.assert_array_equal(cross_bound(lows, np.zeros(4), 0.4), [3, -np.inf])


@pytest.mark.parametrize(("bearings", "miscoverage"), [(3, 0.2), (8, 0.1), (0, 0.2)])
def test_with_too_few_bearings_there_is_no_promise(bearings: int, miscoverage: float) -> None:
    bound = cross_bound(np.full((bearings, 2), 5.0), np.zeros(bearings), miscoverage)
    np.testing.assert_array_equal(bound, [-np.inf, -np.inf])


@given(st.integers(4, 12), st.integers(0, 2**32 - 1))
def test_the_order_of_the_calibration_bearings_does_not_matter(bearings: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    lows, margins, order = rng.normal(size=(bearings, 3)), rng.normal(size=bearings), rng.permutation(bearings)
    np.testing.assert_array_equal(cross_bound(lows, margins, 0.2), cross_bound(lows[order], margins[order], 0.2))


TRIALS, ROWS = 4000, 60


def simulated(rng: np.random.Generator, bearings: int, *, heavy: bool) -> tuple[Double, Double]:
    """[trials, bearings + 1, rows] what is real and [trials, bearings] what each bearing teaches; the last is new.

    Each bearing has its own bias, which lasts its whole life: that is why whole bearings calibrate.
    """
    size = (TRIALS, bearings + 1)
    bias = rng.standard_t(2, size) if heavy else rng.normal(size=size)
    real = bias[..., None] + 0.3 * rng.normal(size=(*size, ROWS))
    return real, real[:, :bearings].mean(axis=-1)


# Share of the new bearings in which the bound is kept in every row: the crossed one, the one of a single model, and
# with a margin that treats the rows of a bearing as if they were different bearings. The first two are also the
# figures of the simulation that was made while planning, with the same generator.
KEPT = {
    ("normal", 9, 0.1): (0.903, 0.921, 0.753),
    ("normal", 9, 0.2): (0.795, 0.823, 0.589),
    ("normal", 13, 0.1): (0.928, 0.940, 0.731),
    ("normal", 13, 0.2): (0.856, 0.873, 0.587),
    ("normal", 16, 0.1): (0.939, 0.948, 0.742),
    ("normal", 16, 0.2): (0.819, 0.835, 0.578),
    ("heavy", 9, 0.1): (0.903, 0.918, 0.829),
    ("heavy", 9, 0.2): (0.799, 0.823, 0.670),
    ("heavy", 13, 0.1): (0.926, 0.932, 0.788),
    ("heavy", 13, 0.2): (0.853, 0.869, 0.660),
    ("heavy", 16, 0.1): (0.939, 0.945, 0.814),
    ("heavy", 16, 0.2): (0.835, 0.847, 0.654),
}


def test_a_new_bearing_like_the_others_keeps_the_bound_as_often_as_promised() -> None:
    """During its whole life. The model of each bearing is the mean of the others, which with so few is unstable."""
    rng = np.random.default_rng(7)
    for (spread, bearings, miscoverage), expected in KEPT.items():
        real, taught = simulated(rng, bearings, heavy=spread == "heavy")
        without = (taught.sum(axis=1, keepdims=True) - taught) / (bearings - 1)
        excess = without[..., None] - real[:, :bearings]
        crossed = single = by_rows = 0
        for trial in range(TRIALS):
            margins, new = excess[trial].max(axis=-1), real[trial, -1]
            whole = taught[trial].mean()
            crossed += cross_bound(without[trial][:, None], margins, miscoverage)[0] <= new.min()
            single += single_bound(np.array([whole]), margins, miscoverage)[0] <= new.min()
            by_rows += whole - conformal_quantile(excess[trial].ravel(), miscoverage) <= new.min()
        assert (crossed / TRIALS, single / TRIALS, by_rows / TRIALS) == pytest.approx(expected, abs=6e-4)
        low, high = (0.90, 0.94) if miscoverage == 0.1 else (0.795, 0.86)
        assert low <= crossed / TRIALS <= high
        assert by_rows / TRIALS < 1 - miscoverage - 0.05


def test_the_quantile_of_the_scores_needs_enough_bearings() -> None:
    assert conformal_quantile(np.arange(1.0, 10), 0.1) == 9
    assert conformal_quantile(np.arange(8.0), 0.1) == math.inf
    assert conformal_quantile(np.arange(1.0, 20), 0.05) == 19
    assert conformal_quantile(np.arange(1.0, 5), 0.2) == 4
    assert conformal_quantile(np.arange(1.0, 100), 0.29) == 71  # 0.71 x 100 is 71.0 and not a little more
    assert conformal_quantile(np.zeros(0), 0.2) == math.inf


def test_a_single_model_loses_the_same_margin_in_every_row() -> None:
    low = np.array([np.nan, 3.0, 2.0])
    assert single_bound(low, np.array([0.1, 0.5, 0.2, 0.4]), 0.2) == pytest.approx([-np.inf, 2.5, 1.5])
    assert single_bound(low, np.array([0.1, 0.5, 0.2]), 0.2).tolist() == [-np.inf] * 3  # three do not promise 80 %


def test_a_fault_enters_the_set_unless_new_bearings_rule_it_out() -> None:
    """Four bearings, whose worst records gave 0.9, 0.4, 0.8 and 0.7 to the real fault."""
    real = np.array([0.95, 0.9, 0.4, 0.99, 0.8, 0.7])
    bearings = np.array([1, 1, 2, 2, 3, 4])
    threshold = fault_threshold(real, bearings, 0.2)
    assert threshold == pytest.approx(0.6)
    answers = np.array([[0.5, 0.4, 0.1], [0.98, 0.01, 0.01], [0.34, 0.33, 0.33]])
    assert fault_set(answers, threshold).tolist() == [[True, True, False], [True, False, False], [True, False, False]]
    assert fault_threshold(real, bearings, 0.1) == 1  # four bearings do not promise 90 %
    assert fault_set(answers, 1.0).all()


def test_the_set_holds_the_real_fault_in_every_record_of_a_new_bearing_as_often_as_promised() -> None:
    """Nine calibration bearings and a new one. Some of them, whole, look like another class."""
    rng = np.random.default_rng(0)
    trials, records = 3000, 20
    held, sizes = 0, 0.0
    for _ in range(trials):
        clear = rng.normal(1.5, 1.0, 10)[:, None] + rng.normal(0, 0.3, (10, records))  # log-odds of the real one
        real = 1 / (1 + np.exp(-clear))
        threshold = fault_threshold(real[:9].ravel(), np.repeat(np.arange(9), records), 0.2)
        answer = fault_set(np.stack([real[9], 1 - real[9]], axis=1), threshold)
        held, sizes = held + bool(answer[:, 0].all()), sizes + answer.sum(axis=1).mean()
    assert 0.79 < held / trials < 0.9  # above the promise, because the most likely one is always in the set
    assert 1 < sizes / trials < 1.2  # and naming both of them every time would not be an answer


def odds(probability: Double) -> Double:
    return np.log(probability / (1 - probability))


def test_a_calibrated_probability_happens_as_often_as_it_says() -> None:
    """The scores are the real log-odds, tripled and moved. The fit has to undo it."""
    rng = np.random.default_rng(0)
    bearings = np.repeat(np.arange(200), 50)
    real = 1 / (1 + np.exp(-rng.normal(0, 1.5, len(bearings))))
    positive = rng.random(len(bearings)) < real
    found = calibrate(3 * odds(real) + 4, positive, bearings)
    assert (1 / found.slope, -found.offset / found.slope) == pytest.approx((3, 4), rel=0.05)
    assert found.prevalence == pytest.approx(positive.mean())


def test_a_bearing_with_many_rows_does_not_calibrate_for_the_others() -> None:
    scores = np.array([0.0] * 1000 + [0.0] * 3 + [1.0] * 3)
    positive = np.array([True] * 1000 + [False] * 3 + [True] * 3)
    found = calibrate(scores, positive, np.repeat([1, 2, 3], [1000, 3, 3]))
    assert found.prevalence == pytest.approx(2 / 3)
    assert 1 / (1 + math.exp(-found.offset)) == pytest.approx((3 / 4 + 1 / 3) / 2)  # one bearing of each kind at zero


def test_three_bearings_do_not_give_a_certainty() -> None:
    """The scores separate both kinds without a mistake, and the most that three bearings can say is four fifths."""
    scores, positive = np.array([-50.0, -40, -30, 30, 40, 50]), np.array([False] * 3 + [True] * 3)
    slope, offset, _ = calibrate(scores, positive, np.arange(6))
    given = 1 / (1 + np.exp(-(slope * scores + offset)))
    assert given[:3].max() < 0.3
    assert given[3:].min() > 0.7
    assert given.max() < 0.87


def test_nothing_can_be_calibrated_with_one_kind_of_bearing() -> None:
    with pytest.raises(ValueError, match="all of one kind"):
        calibrate(np.arange(3.0), np.ones(3, dtype=np.bool_), np.arange(3))


def test_the_same_evidence_means_less_where_the_damage_is_rare() -> None:
    given = np.array([0.0, 0.5, 0.9, 1.0])
    assert with_prevalence(given, 0.5, 0.01) == pytest.approx([0, 0.01, 0.09 / 1.08, 1])
    assert with_prevalence(given, 0.3, 0.3) == pytest.approx(given)
    assert with_prevalence(with_prevalence(given, 0.3, 0.02), 0.02, 0.3) == pytest.approx(given)
    with pytest.raises(ValueError, match="between 0 and 1"):
        with_prevalence(given, 0.5, 0.0)


def test_the_service_can_use_it_without_anything_but_numpy() -> None:
    code = "import sys, neurophm.uncertainty; print({'torch', 'polars', 'scipy'} & set(sys.modules))"
    assert subprocess.check_output([sys.executable, "-c", code], text=True).strip() == "set()"
