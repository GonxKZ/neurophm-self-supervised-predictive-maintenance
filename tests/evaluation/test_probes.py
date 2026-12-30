"""What the probes say about representations whose content is known."""

import numpy as np
import pytest

from neurophm.contracts.arrays import Double, Index, Single
from neurophm.evaluation.probes import fifths, identity_probe, linear_probe, nearest_probe, state_probe
from neurophm.evaluation.statistics import permutation_test
from support import case

BEARINGS, ROWS, WIDTH = 8, 100, 6
OWNER = np.repeat(np.arange(BEARINGS), ROWS)
MINUTES = np.tile(np.arange(float(ROWS)), BEARINGS)
STATES = np.concatenate([fifths(MINUTES[:ROWS], ROWS - 1.0)] * BEARINGS)


def vectors(*, name: float = 0.0, wear: float = 0.0, seed: int = 0) -> Single:
    """Noise, plus what is fixed in each bearing and what grows during its life."""
    rng = np.random.default_rng(seed)
    who, how = rng.normal(size=(BEARINGS, WIDTH)), rng.normal(size=WIDTH)
    noise = rng.normal(size=(len(OWNER), WIDTH))
    return (noise + name * who[OWNER] + wear * MINUTES[:, None] / ROWS * how).astype(np.float32)


def test_a_representation_that_names_the_bearing_is_recognised_and_noise_is_not() -> None:
    assert identity_probe(vectors(name=5), OWNER, MINUTES).min() > 0.9
    chance = [identity_probe(vectors(seed=seed), OWNER, MINUTES).mean() for seed in range(5)]
    assert np.mean(chance) == pytest.approx(1 / BEARINGS, abs=0.03)


def test_the_identity_is_asked_later_than_it_was_learnt() -> None:
    """The mark of each bearing changes half way, so what was learnt on the first half is not there any more."""
    changed = np.where(MINUTES < 50, OWNER, (OWNER + 1) % BEARINGS)
    marks = np.eye(BEARINGS, dtype=np.float32)[changed]
    assert identity_probe(marks, OWNER, MINUTES).tolist() == [0] * BEARINGS


def test_the_two_halves_of_the_identity_do_not_share_the_rows_that_a_vector_reads() -> None:
    """The mark lasts sixteen minutes after the half, as in a vector that reads the sixteen rows before it."""
    lasting = np.where((MINUTES < 50 + 16)[:, None], np.eye(BEARINGS)[OWNER], np.eye(BEARINGS)[(OWNER + 1) % BEARINGS])
    assert identity_probe(lasting.astype(np.float32), OWNER, MINUTES).tolist() == [0] * BEARINGS
    assert identity_probe(lasting.astype(np.float32), OWNER, MINUTES, gap=0).min() > 0.2


def test_a_short_bearing_is_scored_with_its_last_row() -> None:
    marks = np.eye(3, dtype=np.float32)[[0, 0, 0, 1, 1, 1, 2, 2]]
    minutes = np.array([0.0, 1, 2, 0, 1, 2, 0, 1])
    owner = np.array([4, 4, 4, 7, 7, 7, 9, 9])
    assert identity_probe(marks, owner, minutes).tolist() == [1, 1, 1]
    with pytest.raises(ValueError, match="bearing 9 has 1 rows"):
        identity_probe(marks[:7], owner[:7], minutes[:7])


def test_a_representation_that_carries_the_wear_tells_the_last_fifth_from_the_first() -> None:
    assert state_probe(vectors(wear=8), OWNER, STATES).min() > 0.95
    noise = [state_probe(vectors(seed=seed), OWNER, STATES).mean() for seed in range(5)]
    assert np.mean(noise) == pytest.approx(0.5, abs=0.05)


def test_what_only_names_the_bearing_says_nothing_about_a_new_one() -> None:
    """Inside a bearing its vectors are all the same, so every pair is a tie."""
    marks = np.eye(BEARINGS, dtype=np.float32)[OWNER]
    assert state_probe(marks, OWNER, STATES).tolist() == [0.5] * BEARINGS


def test_the_state_probe_has_not_seen_the_bearing_that_it_scores() -> None:
    """One bearing wears the other way round. If its own rows had been learnt, it would not come out so wrong."""
    wear = np.where(OWNER == 3, -1, 1) * (MINUTES / ROWS - 0.5)
    own = np.eye(BEARINGS)[OWNER] * MINUTES[:, None] / ROWS  # a column for each bearing that would give it away
    found = state_probe(np.column_stack([wear, 0.01 * own]).astype(np.float32), OWNER, STATES)
    assert found[3] < 0.05
    assert np.delete(found, 3).min() > 0.95


def test_the_labels_of_the_state_come_from_the_clock() -> None:
    """A bearing whose level rises at once and one whose level rises at the end get the same ones."""
    early, late = case("toy/0", start=16), case("toy/1", start=90)
    assert early.trajectory.alarm != late.trajectory.alarm
    one, other = (fifths(c.trajectory.minutes, c.ending.minute) for c in (early, late))
    assert one.tolist() == other.tolist() == [0] * 20 + [-1] * 60 + [1] * 20


def test_with_the_labels_shuffled_between_bearings_a_probe_falls_in_the_band_of_chance() -> None:
    """Four and three bearings of two classes that can be told apart: only one of the 35 arrangements is right."""
    classes = np.array([0, 0, 0, 0, 1, 1, 1])
    rng = np.random.default_rng(3)
    owner = np.repeat(np.arange(7), 4)
    centre = 3 * classes[:, None] + rng.normal(size=(7, WIDTH))
    seen = (centre[owner] + rng.normal(size=(len(owner), WIDTH))).astype(np.float32)

    def accuracy(labels: Index) -> float:
        """Leaving out one bearing at a time."""
        right = 0
        for bearing in range(7):
            train = np.flatnonzero(owner != bearing)
            answers = linear_probe(seen[train], labels[owner[train]], np.ones(len(train)), seen[owner == bearing])
            right += int(answers.mean(axis=0).argmax() == labels[bearing])
        return right / 7

    found = permutation_test(classes, accuracy)
    assert (found.value, found.arrangements) == (1, 35)
    assert found.p == pytest.approx(1 / 35)
    assert found.chance < 1
    shuffled = np.array([0, 1, 0, 1, 0, 1, 0])
    assert accuracy(shuffled) <= found.chance


def two_classes(rng: np.random.Generator, rows: int) -> tuple[Single, Index]:
    labels = np.arange(rows) % 2
    return (rng.normal(size=(rows, 3)) + 6 * labels[:, None]).astype(np.float32), labels


def test_a_probe_answers_with_one_probability_per_class_also_for_the_ones_without_labels() -> None:
    rng = np.random.default_rng(0)
    train, labels = two_classes(rng, 40)
    test, real = two_classes(rng, 20)
    for answers in (
        linear_probe(train, labels, np.ones(40), test, classes=3),
        nearest_probe(train, labels, test, 5, classes=3),
    ):
        assert answers.shape == (20, 3)
        assert answers.sum(axis=1) == pytest.approx(1)
        assert answers[:, 2].max() == 0
        assert answers.argmax(axis=1).tolist() == real.tolist()


def test_with_a_single_labelled_class_there_is_a_single_answer() -> None:
    train, _ = two_classes(np.random.default_rng(0), 4)
    assert linear_probe(train, np.array([1, 1, 1, 1]), np.ones(4), train[:2]).tolist() == [[0, 1], [0, 1]]
    assert nearest_probe(train, np.array([1, 1, 1, 1]), train[:2], 20).tolist() == [[0, 1], [0, 1]]


def test_a_probe_does_not_mind_the_scale_of_a_column_or_what_is_missing() -> None:
    rng = np.random.default_rng(0)
    train, labels = two_classes(rng, 60)
    test, real = two_classes(rng, 20)
    scale = np.array([1e-6, 1, 1e6], dtype=np.float32)
    plain = linear_probe(train, labels, np.ones(60), test)
    assert linear_probe(train * scale, labels, np.ones(60), test * scale) == pytest.approx(plain, abs=1e-3)
    train[::7, 0], test[::3, 1] = np.nan, np.nan
    assert (linear_probe(train, labels, np.ones(60), test).argmax(axis=1) == real).mean() > 0.9


def test_a_constant_column_of_training_does_not_explode_on_the_other_side() -> None:
    rng = np.random.default_rng(0)
    train, labels = two_classes(rng, 40)
    test, real = two_classes(rng, 20)
    still = np.column_stack([train, np.full(40, 0.1)]).astype(np.float32)
    moved = np.column_stack([test, np.full(20, 0.2)]).astype(np.float32)
    assert linear_probe(still, labels, np.ones(40), moved).argmax(axis=1).tolist() == real.tolist()


def test_a_bearing_with_many_rows_does_not_outvote_the_others() -> None:
    """The weights decide: with one per bearing, three short bearings win over a long one that says the opposite."""
    column = np.concatenate([np.full(1000, 1.0), np.full(3, 1.0), np.full(3, -1.0)])[:, None].astype(np.float32)
    labels = np.concatenate([np.zeros(1000), np.ones(3), np.zeros(3)]).astype(np.int64)
    asked = np.ones((1, 1), dtype=np.float32)
    by_row: Double = np.ones(1006)
    by_bearing = np.concatenate([np.full(1000, 1 / 1000), np.ones(6)])
    assert linear_probe(column, labels, by_row, asked)[0, 1] < 0.1
    assert linear_probe(column, labels, by_bearing, asked)[0, 1] > 0.5
