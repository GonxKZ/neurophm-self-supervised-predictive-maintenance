"""The matches, against comparing every pair of places, and the entropy, against `antropy`."""

import math

import antropy
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from neurophm.contracts.arrays import Double
from neurophm.signal.entropy import coarse, match_counts, multiscale_entropy, sample_entropy


def noise(length: int, seed: int = 0) -> Double:
    return np.random.default_rng(seed).normal(0, 1, length)


def by_brute_force(x: Double, r: float) -> tuple[int, int]:
    values = x.tolist()
    pairs = triples = 0
    for i in range(len(values) - 2):
        for j in range(i + 1, len(values) - 2):
            if abs(values[i] - values[j]) <= r and abs(values[i + 1] - values[j + 1]) <= r:
                pairs += 1
                triples += abs(values[i + 2] - values[j + 2]) <= r
    return pairs, triples


@pytest.mark.parametrize("length", [4, 5, 63, 64, 65, 66, 67, 128, 130, 400])
def test_the_matches_are_those_of_comparing_every_pair(length: int) -> None:
    """The lengths go around those of the blocks in which the lags are compared."""
    for x in (noise(length), np.round(noise(length)), np.sin(np.arange(length))):
        for r in (0.2, 0.5, 1.0):
            assert match_counts(x, r) == by_brute_force(x, r)


@settings(deadline=None)  # a machine with other work takes longer now and then
@given(st.lists(st.integers(-4, 4), min_size=4, max_size=90), st.sampled_from([0.5, 1.0, 2.0]))
def test_the_matches_with_many_equal_distances(values: list[int], r: float) -> None:
    """Whole numbers put many pairs exactly at the tolerance, which counts as a match."""
    x = np.array(values, dtype=np.float64)
    assert match_counts(x, r) == by_brute_force(x, r)


def test_a_known_case_by_hand() -> None:
    """Places 0, 1, 2 and 3 hold (1, 2), (2, 1), (1, 2) and (2, 1), followed by 1, 2, 1 and 9."""
    assert match_counts(np.array([1.0, 2, 1, 2, 1, 9]), 0.5) == (2, 1)


@pytest.mark.parametrize("length", [300, 2560])
def test_the_entropy_is_that_of_antropy(length: int) -> None:
    for x in (noise(length), np.cumsum(noise(length)), np.sin(np.arange(length) / 5) + 0.1 * noise(length)):
        r = 0.2 * float(x.std())
        assert sample_entropy(x, r) == pytest.approx(antropy.sample_entropy(x, order=2, tolerance=r), rel=1e-12)


def test_the_entropy_does_not_exist_if_nothing_matches() -> None:
    assert math.isnan(sample_entropy(np.array([0.0, 10, 30, 70, 150]), 1))


@pytest.mark.parametrize(("length", "r", "message"), [(3, 0.2, "at least 4 samples"), (10, 0.0, "has to be positive")])
def test_what_has_no_entropy_is_an_error(length: int, r: float, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        match_counts(noise(length), r)


def test_a_tolerance_that_is_not_a_number_is_an_error() -> None:
    with pytest.raises(ValueError, match="has to be positive"):
        match_counts(noise(10), math.nan)


def test_a_coarser_scale_averages_blocks() -> None:
    np.testing.assert_array_equal(coarse(np.arange(8.0), 3), [1, 4])


def test_the_tolerance_of_every_scale_is_that_of_the_first_samples() -> None:
    """White noise has less and less spread when it is averaged, so with one tolerance its entropy falls."""
    x = noise(6000)
    values = multiscale_entropy(x)
    r = 0.2 * x[:2560].std()
    expected = [sample_entropy(coarse(x[:2560], scale), r) for scale in (1, 2, 3, 4, 5)]
    np.testing.assert_allclose(values, expected, rtol=1e-12)
    assert (np.diff(values) < 0).all()


@settings(deadline=None)
@given(st.integers(-10, 10))
def test_the_entropy_does_not_depend_on_the_amplitude(power: int) -> None:
    """With a power of two every product is exact, and no pair crosses the tolerance by rounding."""
    x = noise(300)
    np.testing.assert_array_equal(multiscale_entropy(2.0**power * x), multiscale_entropy(x))
