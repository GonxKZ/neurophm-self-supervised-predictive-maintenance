"""The metrics of remaining life, against the values that anybody can work out by hand."""

import math

import numpy as np
import pytest

from neurophm.contracts.arrays import Double
from neurophm.evaluation.life import (
    alpha_lambda,
    convergence,
    horizon,
    phm2012,
    quantile_loss,
    relative_accuracy,
)

TENS = np.arange(0, 100, 10.0)  # ten instants of a bearing that stops at minute 100
LEFT = 100 - TENS


def off_by(minutes: float, at: int) -> Double:
    """The right answer, except in one instant."""
    predicted = LEFT.copy()
    predicted[at] += minutes
    return predicted


@pytest.mark.parametrize(
    ("predicted", "expected"),
    [(LEFT, 100), (off_by(21, 5), 40), (off_by(21, 9), 0), (off_by(20, 9), 100), (np.full(10, 20.0), 40)],
    ids=["exact", "out at 50 and back at 60", "out at the end", "at the edge", "a constant"],
)
def test_the_horizon_counts_from_the_last_time_that_the_prediction_enters_the_band(
    predicted: Double, expected: float
) -> None:
    assert horizon(LEFT, predicted, 100) == expected


@pytest.mark.parametrize("life", [100, 250, 1000])
def test_always_answering_a_fifth_of_the_life_gets_two_fifths_of_horizon(life: int) -> None:
    """Twice the band, whatever the life is and without having looked at any sensor."""
    left = life - np.arange(0, life, life / 100)
    assert horizon(left, np.full(100, 0.2 * life), life) == pytest.approx(0.4 * life)


def test_alpha_lambda_is_a_cone_that_closes_as_the_end_gets_near() -> None:
    assert alpha_lambda(LEFT, 1.19 * LEFT)
    assert not alpha_lambda(LEFT, 1.21 * LEFT)
    assert alpha_lambda(LEFT, 0.81 * LEFT)
    assert not alpha_lambda(LEFT, 0.79 * LEFT)


def test_relative_accuracy_goes_below_zero() -> None:
    assert relative_accuracy(np.array([50.0, 10.0]), np.array([50.0, 30.0])).tolist() == [1, -1]


def test_the_convergence_of_a_constant_error_is_the_centre_of_a_rectangle() -> None:
    assert convergence(np.array([0.0, 5, 10]), np.full(3, 2.0)) == pytest.approx(math.hypot(5, 1))
    assert convergence(np.array([40.0, 45, 50]), np.full(3, 2.0)) == pytest.approx(math.hypot(5, 1))
    assert convergence(np.array([0.0, 5, 10]), np.zeros(3)) == 0


def test_an_error_that_falls_soon_converges_before_one_that_lasts() -> None:
    minutes = np.arange(0, 101, 10.0)
    assert convergence(minutes, 10 * np.exp(-minutes / 10)) < convergence(minutes, 10 * np.exp(-minutes / 50))


def test_the_score_of_the_challenge_forgives_an_early_answer_more_than_a_late_one() -> None:
    assert phm2012(np.full(3, 100.0), np.array([100.0, 105, 80])) == pytest.approx([1, 0.5, 0.5])


def test_the_quantile_loss_is_least_at_the_quantile() -> None:
    values = np.arange(1.0, 101)

    def cost(answer: float, level: float) -> float:
        return float(quantile_loss(values, np.full(100, answer), level).mean())

    assert min(range(5, 60), key=lambda q: cost(q, 0.1)) == pytest.approx(10, abs=1)
    assert min(range(5, 60), key=lambda q: cost(q, 0.5)) == pytest.approx(50, abs=1)
    assert quantile_loss(np.array([10.0, 10]), np.array([8.0, 12]), 0.1) == pytest.approx([0.2, 1.8])
