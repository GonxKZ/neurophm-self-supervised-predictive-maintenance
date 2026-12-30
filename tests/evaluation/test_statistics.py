"""Comparisons between a few bearings, against SciPy, against counting every case and against values known by hand."""

import math
from collections import Counter
from itertools import product
from typing import cast

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from scipy import stats

from neurophm.contracts.arrays import Double, Index
from neurophm.evaluation.statistics import (
    compare,
    draws,
    effect,
    holm,
    permutation_test,
    rate,
    share_interval,
    signed_rank,
)

ONE_BENCH = np.zeros(8, dtype=np.int64)


def by_hand(values: Double) -> float:
    """Every way of giving signs to the same differences, and how many reach the sum of ranks that was seen."""
    values = values[values != 0]
    ranks = stats.rankdata(np.abs(values))
    seen = ranks[values > 0].sum()
    sums: Double = np.array(list(product([0, 1], repeat=len(values))), dtype=np.float64) @ ranks
    return float((sums >= seen - 1e-9).mean())


@given(st.lists(st.integers(-500, 500).filter(bool), min_size=1, max_size=12, unique_by=abs))
def test_without_ties_the_rank_test_is_the_exact_one_of_scipy(values: list[int]) -> None:
    expected = cast("float", stats.wilcoxon(values, alternative="greater", method="exact").pvalue)
    assert signed_rank(np.array(values, dtype=np.float64)) == pytest.approx(expected)


@given(st.lists(st.sampled_from([-2.0, -1.0, 0.0, 1.0, 2.0, 3.0]), min_size=1, max_size=9))
def test_with_ties_the_rank_test_is_still_exact(values: list[float]) -> None:
    """SciPy goes over to the normal approximation, which for eight bearings is not good enough."""
    expected = by_hand(np.array(values)) if any(values) else 1.0
    assert signed_rank(np.array(values)) == pytest.approx(expected)


def test_the_least_p_depends_on_how_many_bearings_there_are() -> None:
    assert signed_rank(np.arange(1.0, 6)) == 1 / 32
    assert signed_rank(np.arange(1.0, 9)) == 1 / 256
    assert signed_rank(-np.arange(1.0, 9)) == 1
    assert signed_rank(np.zeros(5)) == 1


def test_the_same_difference_written_in_two_ways_is_a_tie() -> None:
    assert signed_rank(np.array([0.1 + 0.2, -0.3])) == by_hand(np.array([0.3, -0.3]))


def test_a_reduction_is_the_error_that_the_method_removes_from_each_bearing() -> None:
    reference = np.array([10.0, 20, 30, 40, 50, 60, 70, 80])
    found = compare(0.7 * (reference + 0.5) - 0.5, reference, ONE_BENCH)
    assert (found.value, found.low, found.high) == pytest.approx((0.3, 0.3, 0.3))
    assert (found.wins, found.bearings, found.p) == (8, 8, 1 / 256)


def test_a_reduction_is_tested_against_its_threshold() -> None:
    reference = np.linspace(20, 90, 8)
    method = reference * np.array([0.7, 0.72, 0.74, 0.76, 0.78, 0.8, 0.82, 0.84])
    assert compare(method, reference, ONE_BENCH, threshold=0.1).p == 1 / 256
    assert compare(method, reference, ONE_BENCH, threshold=0.5).p == 1
    assert compare(method, reference, ONE_BENCH, threshold=0.5).wins == 8  # winning is having less error


def test_an_error_of_zero_does_not_rule_over_the_rest() -> None:
    """Its logarithm would be infinite. Half a minute is added to both errors."""
    found = compare(np.array([0.0, 10.0]), np.array([0.5, 10.0]), np.zeros(2, dtype=np.int64))
    assert found.value == pytest.approx(1 - math.exp(-math.log(2) / 2))


# Mean absolute error in minutes of 14 bearings of XJTU-SY and 13 of FEMTO, after the alarm and with 256 minutes or
# less left, leaving out one bearing at a time: that of a constant and that of a line with the RMS. They were measured
# while the project was planned, with the RMS per minute that Zenodo 24909210 publishes.
XJTU = np.array(
    [
        [26.0, 30.69, 19.26, 41.0, 31.5, 25.98, 71.13, 44.0, 51.52, 37.84, 91.56, 35.5, 22.29, 23.6],
        [6.0, 32.78, 53.05, 24.41, 8.78, 19.15, 89.07, 8.43, 47.91, 17.92, 68.32, 5.23, 27.64, 16.63],
    ]
)
FEMTO = np.array(
    [
        [41.42, 23.79, 39.77, 28.0, 51.5, 38.54, 52.0, 35.34, 24.51, 93.57, 93.57, 39.5, 46.0],
        [51.42, 14.08, 51.47, 24.93, 28.71, 38.79, 16.9, 40.7, 30.46, 90.99, 86.7, 32.94, 16.59],
    ]
)


@pytest.mark.parametrize(
    ("errors", "expected", "p", "wins"),
    [
        ([XJTU, FEMTO], (0.299, 0.12, 0.45), 0.013, 18),
        ([XJTU], (0.386, 0.09, 0.59), 0.030, 10),
        ([FEMTO], (0.191, -0.01, 0.37), 0.305, 8),
    ],
    ids=["both", "XJTU-SY", "FEMTO"],
)
def test_the_comparison_repeats_the_one_that_was_made_while_planning(
    errors: list[Double], expected: tuple[float, float, float], p: float, wins: int
) -> None:
    constant, line = np.concatenate(errors, axis=1)
    found = compare(line, constant, np.repeat(np.arange(len(errors)), [bench.shape[1] for bench in errors]))
    assert found.value == pytest.approx(expected[0], abs=1e-3)
    assert (found.low, found.high) == pytest.approx(expected[1:], abs=0.012)  # another generator draws the bearings
    assert 2 * found.p == pytest.approx(p, abs=1e-3)  # that p had two sides
    assert found.wins == wins


def test_the_interval_draws_whole_bearings_inside_each_bench() -> None:
    """With one value per bench there is nothing to draw, however different the benches are."""
    benches = np.array([0, 0, 0, 1, 1])
    chosen = draws(benches, seed=0, times=500)
    assert chosen.shape == (500, 5)
    assert np.isin(chosen, [0, 1, 2]).sum(axis=1).tolist() == [3] * 500
    found = effect(np.array([1.0, 1, 1, 9, 9]), benches)
    assert (found.value, found.low, found.high) == pytest.approx((4.2, 4.2, 4.2))


def test_a_mean_far_from_the_threshold_can_be_told_with_five_bearings_if_it_is_assumed_normal() -> None:
    values, benches = np.array([0.55, 0.6, 0.5, 0.58, 0.52]), np.zeros(5, dtype=np.int64)
    assert effect(values, benches, threshold=1 / 3).p == 1 / 32
    student = effect(values, benches, threshold=1 / 3, test="student").p
    assert student == pytest.approx(stats.ttest_1samp(values, 1 / 3, alternative="greater").pvalue)
    assert student < 0.001


@pytest.mark.parametrize(("value", "expected"), [(0.4, 0.0), (1 / 3, 1.0), (0.2, 1.0)])
def test_bearings_that_are_all_the_same_are_on_one_side_or_the_other(value: float, expected: float) -> None:
    same = np.full(5, value)
    assert effect(same, np.zeros(5, dtype=np.int64), threshold=1 / 3, test="student").p == expected


@pytest.mark.parametrize("bearings", [0, 1])
def test_a_single_bearing_says_nothing_about_the_next_one(bearings: int) -> None:
    with pytest.raises(ValueError, match="at least two bearings"):
        effect(np.ones(bearings), np.zeros(bearings, dtype=np.int64))


def test_what_is_not_paired_is_not_compared() -> None:
    with pytest.raises(ValueError, match="one value per bearing"):
        compare(np.ones(3), np.ones(4), np.zeros(4, dtype=np.int64))
    with pytest.raises(ValueError, match="cannot be negative"):
        compare(np.array([-1.0, 1]), np.ones(2), np.zeros(2, dtype=np.int64))


def test_holm_multiplies_the_smallest_p_by_all_the_tests_and_the_next_by_one_less() -> None:
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])  # the order of the p is kept
    assert holm([0.9, 0.8]) == [1, 1]
    assert holm([]) == []


@given(st.lists(st.floats(0, 1), min_size=1, max_size=10))
def test_the_worst_case_of_holm_is_multiplying_by_all_the_tests(p: list[float]) -> None:
    for corrected, one in zip(holm(p), p, strict=True):
        assert one <= corrected <= min(1, len(p) * one) + 1e-12


def test_a_perfect_separation_of_four_and_three_bearings_is_one_of_35() -> None:
    labels = np.array([0, 0, 0, 0, 1, 1, 1])

    def distance(given: Index) -> float:
        return float(np.arange(7)[given == 1].mean() - np.arange(7)[given == 0].mean())

    found = permutation_test(labels, distance)
    assert (found.value, found.arrangements) == (3.5, 35)
    assert found.p == pytest.approx(1 / 35)
    assert found.chance == pytest.approx(np.quantile([distance(np.array(a)) for a in arrangements(labels)], 0.95))


def arrangements(labels: Index) -> set[tuple[int, ...]]:
    own = sorted(labels.tolist())
    return {row for row in product(sorted(set(own)), repeat=len(own)) if sorted(row) == own}


def test_every_different_arrangement_is_tried_once() -> None:
    labels = np.array([2, 0, 1, 1, 0])
    tried: list[tuple[int, ...]] = []

    def note(given: Index) -> float:
        tried.append(tuple(given.tolist()))
        return 0.0

    found = permutation_test(labels, note)
    assert tried[0] == (2, 0, 1, 1, 0)  # the real one
    assert Counter(tried[1:]) == Counter(arrangements(labels))
    assert (found.arrangements, found.p) == (30, 1)


def test_with_too_many_arrangements_some_are_drawn_and_the_real_one_always_counts() -> None:
    labels = np.repeat(np.arange(4), 5)
    found = permutation_test(labels, lambda given: float((given == labels).mean()), most=200)
    assert (found.value, found.arrangements) == (1.0, 200)
    assert found.p == pytest.approx(1 / 200)
    assert 0.3 < found.chance < 0.6


@pytest.mark.parametrize(
    ("hits", "low", "high"), [(16, 0.794, 1.0), (9, 0.299, 0.802), (8, 0.247, 0.753), (0, 0.0, 0.206)]
)
def test_the_interval_of_a_share_is_the_exact_one(hits: int, low: float, high: float) -> None:
    assert share_interval(hits, 16) == pytest.approx((low, high), abs=5e-4)


def test_no_event_in_h_hours_leaves_a_limit_of_three_over_h() -> None:
    quiet = rate(0, 100)
    assert (quiet.value, quiet.low) == (0, 0)
    assert quiet.high == pytest.approx(-math.log(0.025) / 100)  # both sides: 0.0369
    assert quiet.limit == pytest.approx(-math.log(0.05) / 100)  # one side
    assert quiet.limit == pytest.approx(3 / 100, rel=2e-3)


def test_the_interval_of_a_rate_is_the_exact_one_of_poisson() -> None:
    three = rate(3, 1)
    assert (three.value, three.low, three.high) == pytest.approx((3, 0.6187, 8.7673), abs=1e-3)
    assert rate(3, 10).high == pytest.approx(three.high / 10)
    with pytest.raises(ValueError, match="hours"):
        rate(0, 0)
