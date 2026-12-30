"""The lower bound of the remaining life, with numbers that can be checked by hand."""

import subprocess
import sys

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from neurophm.uncertainty import cross_bound, margin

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


def test_a_new_bearing_like_the_others_is_covered_as_often_as_promised() -> None:
    """Each bearing has its own bias, which lasts its whole life: that is why whole bearings calibrate."""
    rng = np.random.default_rng(0)
    trials, bearings, rows = 4000, 9, 40
    bias = rng.normal(0, 0.5, (trials, bearings + 1, 1))
    errors = bias + rng.normal(0, 0.1, (trials, bearings + 1, rows))  # of low - true in every row
    kept = 0
    for error in errors:
        margins = error[:-1].max(axis=1)
        # The bound of the new one, relative to its real life. All the models give it the same low quantile
        kept += bool((cross_bound(np.repeat(error[-1:], bearings, axis=0), margins, 0.2) <= 0).all())
    assert 0.78 < kept / trials < 0.83


def test_the_service_can_use_it_without_anything_but_numpy() -> None:
    code = "import sys, neurophm.uncertainty; print({'torch', 'polars', 'scipy'} & set(sys.modules))"
    assert subprocess.check_output([sys.executable, "-c", code], text=True).strip() == "set()"
