"""The splits and the health rules that the experiments really read. `Splits` rejects a file that breaks them."""

import hashlib
from collections import Counter
from pathlib import Path

import pytest

from neurophm.config import read_toml
from neurophm.contracts.faults import check_disjoint
from neurophm.contracts.health import HealthRule, HealthRules
from neurophm.contracts.splits import Splits

PROTOCOL = Path(__file__).parents[2] / "protocol"
XJTU = {f"xjtu-sy/{condition}_{number}" for condition in (1, 2, 3) for number in (1, 2, 3, 4, 5)}
# What broke in each bearing, from the table that XJTU-SY publishes. The other four broke in more than one part or
# in the cage.
OUTER = {f"xjtu-sy/{b}" for b in ("1_1", "1_2", "1_3", "2_2", "2_4", "2_5", "3_1", "3_5")}
INNER = {f"xjtu-sy/{b}" for b in ("2_1", "3_3", "3_4")}
LEARNING = {f"femto/{b}" for b in ("1_1", "1_2", "2_1", "2_2", "3_1", "3_2")}  # the official ones of FEMTO


@pytest.fixture(scope="module")
def splits() -> Splits:
    return read_toml(PROTOCOL / "splits.toml", Splits)


def test_the_splits_are_the_agreed_ones(splits: Splits) -> None:
    """Whoever changes the file raises its version, writes why in protocol/deviations/ and changes this value."""
    digest = hashlib.sha256((PROTOCOL / "splits.toml").read_bytes()).hexdigest()
    assert (splits.version, digest) == (1, "d62a60d3b9d9fde839046771c36627a89c6eb2781742ace11b896324b5c6898c")


def test_every_task_has_its_folds(splits: Splits) -> None:
    assert {task: len(folds) for task, folds in splits.tasks.items()} == {
        "xjtu-life": 5,
        "xjtu-condition": 3,
        "xjtu-fault": 5,
        "femto-life": 1,
        "xjtu-to-femto": 1,
        "femto-to-xjtu": 5,
        "hust-fault": 5,
        "uored-fault": 5,
        "hust-to-xjtu": 1,
        "ims-detection": 1,
        "paderborn-life": 5,
    }


def test_no_bearing_is_on_two_sides(splits: Splits) -> None:
    for fold in splits.folds():
        check_disjoint(fold.train, fold.validation, fold.adaptation, fold.test)
        named = [*fold.train, *fold.validation, *fold.adaptation, *fold.test]
        assert len(set(named)) == len(named), fold.name
        # The sensors of IMS hear the bearings next to them, so a trial is never divided
        assert {b for b in named if b.startswith("ims/")} <= {"ims/1", "ims/2", "ims/3"}


def test_every_group_of_xjtu_has_one_bearing_per_condition_and_they_add_up_to_fifteen(splits: Splits) -> None:
    folds = splits.tasks["xjtu-life"]
    for fold in folds:
        assert sorted(b.removeprefix("xjtu-sy/")[0] for b in fold.test) == ["1", "2", "3"]
        assert {*fold.train, *fold.validation, *fold.test} == XJTU
    assert Counter(b for fold in folds for b in fold.test) == Counter(XJTU)


def test_nothing_used_for_pretraining_is_ever_scored(splits: Splits) -> None:
    seen = {*splits.pretraining.train, *splits.pretraining.validation}
    scored = {b for fold in splits.folds() for b in fold.test}
    assert not seen & scored
    assert scored <= set(splits.pretraining.never)
    assert seen >= LEARNING


def test_every_training_of_faults_in_xjtu_has_both_races(splits: Splits) -> None:
    folds = splits.tasks["xjtu-fault"]
    for fold in folds:
        assert OUTER.intersection(fold.train), fold.name
        assert INNER.intersection(fold.train), fold.name
    assert Counter(b for fold in folds for b in fold.test) == Counter(OUTER | INNER)


def test_every_bearing_that_may_lose_its_label_has_a_place_to_be_cut(splits: Splits) -> None:
    """Without a cut it would keep the failure, which nobody would have seen in a bearing without a label."""
    ordered = {b for fold in splits.folds() for order in fold.label_orders for b in order}
    of_life = {b for b in ordered if b.startswith(("xjtu-sy/", "femto/"))}
    assert of_life == XJTU | LEARNING
    assert of_life <= set(splits.cuts)
    assert all(0.5 <= cut <= 0.95 for cut in splits.cuts.values())


def test_only_the_written_exceptions_leave_the_common_rule() -> None:
    rules = read_toml(PROTOCOL / "health.toml", HealthRules)
    assert rules.default == HealthRule()
    assert rules.exceptions == {
        "ims": HealthRule(healthy_minutes=1440, step_minutes=10),
        "xjtu-sy/3_5": HealthRule(healthy_minutes=5, least_records=5),
        "paderborn-ldm": HealthRule(skip_minutes=10.5, speed_exponent=1),
    }
