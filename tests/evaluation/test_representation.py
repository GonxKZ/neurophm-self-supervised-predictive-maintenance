"""The shape of a representation, with matrices whose answer is known."""

import numpy as np
import pytest

from neurophm.contracts.arrays import Double, Index
from neurophm.evaluation.representation import cka, effective_rank, within_bearing


def normal(rng: np.random.Generator, *shape: int) -> Double:
    return rng.normal(size=shape)


def rows_of(bearings: int, each: int) -> Index:
    return np.repeat(np.arange(bearings), each)


def plain(vectors: Double) -> Double:
    """The usual similarity, which only removes the mean of all the rows."""
    centred = vectors - vectors.mean(axis=0)
    return centred @ centred.T


def test_the_effective_rank_counts_the_directions_that_are_used() -> None:
    assert effective_rank(np.eye(6, dtype=np.float32)) == pytest.approx(6, rel=1e-3)
    assert effective_rank(np.ones((50, 8), dtype=np.float32)) == pytest.approx(1, rel=1e-3)
    rng = np.random.default_rng(0)
    three = normal(rng, 200, 3) @ normal(rng, 3, 64)
    assert 2 < effective_rank(three.astype(np.float32)) < 3.01


def test_a_vector_that_only_names_its_bearing_has_no_variance_inside() -> None:
    rng, bearings = np.random.default_rng(0), rows_of(5, 40)
    names = normal(rng, 5, 16)[bearings]
    assert within_bearing(names.astype(np.float32), bearings) == pytest.approx(0, abs=1e-9)
    assert within_bearing(normal(rng, 200, 16).astype(np.float32), bearings) > 0.95
    assert within_bearing(np.ones((200, 16), dtype=np.float32), bearings) == 0


def test_each_bearing_weighs_the_same_in_the_variance() -> None:
    """A thousand rows of a bearing that never moves do not hide the hundred of one that does."""
    bearings = np.repeat([0, 1], [1000, 100])
    column = np.concatenate([np.zeros(1000), np.tile([-1.0, 1.0], 50)])[:, None].astype(np.float32)
    assert within_bearing(column, bearings) == 1
    apart = column + 3 * bearings[:, None].astype(np.float32)
    assert within_bearing(apart, bearings) == pytest.approx(0.5 / (0.5 + 1.5**2))


@pytest.mark.parametrize("bearings", [rows_of(1, 60), rows_of(6, 10), np.arange(60) % 7], ids=["one", "six", "mixed"])
def test_turning_and_scaling_a_representation_does_not_change_it(bearings: Index) -> None:
    rng = np.random.default_rng(0)
    first = normal(rng, 60, 8)
    turn, _ = np.linalg.qr(normal(rng, 8, 8))
    assert cka(first.astype(np.float32), (3 * first @ turn).astype(np.float32), bearings) == pytest.approx(1, abs=1e-6)


def test_two_random_matrices_have_nothing_in_common() -> None:
    """With five times more columns than rows. The usual version says that they are almost the same."""
    rng, one = np.random.default_rng(0), np.zeros(40, dtype=np.int64)
    pairs = [(normal(rng, 40, 200), normal(rng, 40, 200)) for _ in range(50)]
    found = [cka(a.astype(np.float32), b.astype(np.float32), one) for a, b in pairs]
    assert abs(np.mean(found)) < 0.02
    a, b = (plain(side) for side in pairs[0])
    assert float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum())) > 0.8


def test_two_networks_that_only_tell_the_bearings_apart_are_not_alike() -> None:
    """Also with four rows of each one, where centring them and correcting the bias only at the end is not enough."""
    rng, bearings = np.random.default_rng(1), rows_of(15, 4)

    def network() -> Double:
        return 10 * normal(rng, 15, 128)[bearings] + normal(rng, 60, 128)

    pairs = [(network(), network()) for _ in range(15)]
    assert abs(np.mean([cka(a.astype(np.float32), b.astype(np.float32), bearings) for a, b in pairs])) < 0.02


def test_two_networks_that_see_the_same_wear_are_alike() -> None:
    rng, bearings = np.random.default_rng(2), rows_of(10, 20)
    wear = np.tile(np.linspace(0, 1, 20), 10)[:, None]
    one, other = (5 * wear @ normal(rng, 1, 32) + 0.1 * normal(rng, 200, 32) for _ in range(2))
    assert cka(one.astype(np.float32), other.astype(np.float32), bearings) > 0.95


def test_without_variance_there_is_nothing_to_compare() -> None:
    still = np.ones((20, 4), dtype=np.float32)
    assert cka(still, still, rows_of(2, 10)) == 0
