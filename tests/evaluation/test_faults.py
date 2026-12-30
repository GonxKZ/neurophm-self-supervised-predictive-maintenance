"""The metrics of a classification, against scikit-learn."""

import warnings
from collections.abc import Callable
from typing import cast

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from sklearn import metrics

from neurophm.contracts.arrays import Double
from neurophm.evaluation.faults import average_precision, balanced_accuracy, macro_f1

f1_score, balanced_accuracy_score, average_precision_score = (
    cast("Callable[..., float]", getattr(metrics, name))  # they have no types
    for name in ("f1_score", "balanced_accuracy_score", "average_precision_score")
)
pairs = st.lists(st.tuples(st.integers(0, 3), st.integers(0, 3)), min_size=1, max_size=60)


def counted(rows: list[tuple[int, int]]) -> Double:
    counts = np.zeros((4, 4))
    for real, answered in rows:
        counts[real, answered] += 1
    return counts


@given(pairs)
def test_macro_f1_is_the_one_of_scikit_learn(rows: list[tuple[int, int]]) -> None:
    real, answered = zip(*rows, strict=True)
    assert macro_f1(counted(rows)) == pytest.approx(f1_score(real, answered, average="macro"))


@given(pairs)
def test_balanced_accuracy_is_the_one_of_scikit_learn(rows: list[tuple[int, int]]) -> None:
    real, answered = zip(*rows, strict=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # it warns when an answer is not among the real classes
        expected = balanced_accuracy_score(real, answered)
    assert balanced_accuracy(counted(rows)) == pytest.approx(expected)


scored = st.lists(st.tuples(st.booleans(), st.sampled_from([0.0, 0.1, 0.2, 0.5, 0.9])), min_size=1, max_size=40)


@given(scored.filter(lambda rows: any(positive for positive, _ in rows)))
def test_the_area_is_the_one_of_scikit_learn_also_with_ties(rows: list[tuple[bool, float]]) -> None:
    positive, scores = np.array([p for p, _ in rows]), np.array([s for _, s in rows])
    (found,) = average_precision(positive, scores)
    assert found == pytest.approx(average_precision_score(positive, scores))


@given(scored.filter(lambda rows: any(positive for positive, _ in rows)), st.data())
def test_a_row_that_weighs_two_is_two_rows(rows: list[tuple[bool, float]], data: st.DataObject) -> None:
    positive, scores = np.array([p for p, _ in rows]), np.array([s for _, s in rows])
    times = np.array([data.draw(st.integers(0, 3)) for _ in rows])
    (found,) = average_precision(positive, scores, times[None].astype(np.float64))
    if not (times * positive).any():
        assert np.isnan(found)  # nothing to find: the area does not exist
        return
    assert found == pytest.approx(average_precision_score(np.repeat(positive, times), np.repeat(scores, times)))


def test_always_giving_the_same_answer_is_worth_the_share_of_positives() -> None:
    positive = np.array([True] * 3 + [False] * 7)
    assert average_precision(positive, np.zeros(10)).tolist() == [pytest.approx(0.3)]
    always = np.array([[70.0, 0], [30, 0]])  # the most frequent of two classes
    assert balanced_accuracy(always) == 0.5
    assert macro_f1(always) == pytest.approx((2 * 70 / 170) / 2)
