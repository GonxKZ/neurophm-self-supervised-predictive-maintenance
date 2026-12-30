"""The splits and the health rules that the experiments really read, and what keeps them from changing in silence."""

from collections import Counter
from pathlib import Path

import pytest

from evaluation.published import FROZEN, publish, repository
from neurophm.config import UserError, read_toml
from neurophm.contracts.faults import check_disjoint
from neurophm.contracts.health import HealthRule, HealthRules
from neurophm.contracts.splits import Splits
from neurophm.evaluation.hypotheses import HYPOTHESES
from neurophm.evaluation.protocol import Protocol
from neurophm.files import sha256_of
from neurophm.runs import read_run

ROOT = Path(__file__).parents[2]
PROTOCOL = ROOT / "protocol"
XJTU = {f"xjtu-sy/{condition}_{number}" for condition in (1, 2, 3) for number in (1, 2, 3, 4, 5)}
# What broke in each bearing, from the table that XJTU-SY publishes. The other four broke in more than one part or
# in the cage.
OUTER = {f"xjtu-sy/{b}" for b in ("1_1", "1_2", "1_3", "2_2", "2_4", "2_5", "3_1", "3_5")}
INNER = {f"xjtu-sy/{b}" for b in ("2_1", "3_3", "3_4")}
FIRST_DAY = "4c0c668caaef52a1cf80a0902f11e31c85ee3a9e9731e5f4ab0286728228f76c"
LEARNING = {f"femto/{b}" for b in ("1_1", "1_2", "2_1", "2_2", "3_1", "3_2")}  # the official ones of FEMTO


@pytest.fixture(scope="module")
def splits() -> Splits:
    return read_toml(PROTOCOL / "splits.toml", Splits)


def test_nothing_that_is_frozen_has_changed_without_a_reason() -> None:
    """If it fails, its message is the header that protocol/deviations/ needs."""
    Protocol(ROOT).check()


def test_the_fingerprints_of_the_first_day_are_the_same_as_ever() -> None:
    """A change goes to protocol/deviations/. Writing it in frozen.toml instead would leave no trace of it."""
    assert sha256_of(PROTOCOL / "frozen.toml") == FIRST_DAY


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


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return repository(tmp_path)


def edit(root: Path, file: str) -> str:
    """Changes a frozen file and returns the explanation of the check."""
    (root / file).write_text((root / file).read_text() + "\n# another line\n")
    with pytest.raises(UserError, match="is frozen, and it has changed") as caught:
        Protocol(root).check()
    return str(caught.value)


def deviate(root: Path, name: str, explained: str, reason: str = "Two bearings had their names swapped.") -> None:
    """Does what the message says: a file with its header and the reason."""
    header = explained[explained.index("+++") :]
    (root / "protocol" / "deviations" / name).write_text(f"{header}\n\n{reason}\n")


@pytest.mark.parametrize("file", ["protocol/PROTOCOL.md", "protocol/splits.toml", "protocol/health.toml", FROZEN])
def test_a_frozen_file_only_changes_with_its_reason(root: Path, file: str) -> None:
    Protocol(root).check()
    first = edit(root, file)
    assert first.startswith(f"{file} is frozen, and it has changed")
    deviate(root, "trend-names.md", first)
    Protocol(root).check()
    deviate(root, "labels-again.md", edit(root, file))  # and once more, whatever the order of the names
    Protocol(root).check()


def test_a_deviation_without_a_reason_is_not_one(root: Path) -> None:
    deviate(root, "trend-names.md", edit(root, "protocol/health.toml"), reason="")
    with pytest.raises(UserError, match=r"trend-names\.md: it has to be a header .* and, below it, the reason"):
        Protocol(root)
    (root / "protocol" / "deviations" / "trend-names.md").write_text("Two bearings had their names swapped.\n")
    with pytest.raises(UserError, match=r"trend-names\.md: it has to be a header"):
        Protocol(root)


def test_the_changes_of_a_file_follow_one_another(root: Path) -> None:
    explained = edit(root, "protocol/health.toml")
    deviate(root, "trend-names.md", explained)
    deviate(root, "labels-names.md", explained)
    with pytest.raises(UserError, match=r"2 files say that they replace the version .* of protocol/health\.toml"):
        Protocol(root)
    (root / "protocol" / "deviations" / "labels-names.md").unlink()
    deviate(root, "trend-names.md", explained.replace(sha256_of(PROTOCOL / "health.toml"), "0" * 64))
    with pytest.raises(UserError, match=r"0 files say that they replace the version .* of protocol/health\.toml"):
        Protocol(root)
    deviate(root, "trend-names.md", explained.replace("protocol/health.toml", "README.md"))
    with pytest.raises(UserError, match=r"README\.md is not a frozen file"):
        Protocol(root)


def test_a_run_with_other_rules_does_not_back_a_table(root: Path) -> None:
    protocol = Protocol(root)
    good = read_run(publish(root, "baselines/20270101-000000-good"))
    protocol.check_run(good, "baselines")
    data = good.data.model_dump()
    spoilt: dict[str, tuple[dict[str, object], str]] = {
        "running": ({"status": "running"}, "is running: only a finished one can back a table"),
        "failed": ({"status": "failed"}, "is failed"),
        "dirty": ({"code": good.code.model_dump() | {"dirty": True}}, "had changes that are not in Git"),
        "splits": ({"data": data | {"splits_sha256": "0" * 64}}, r"used another version of protocol/splits\.toml"),
        "health": ({"data": data | {"health_sha256": None}}, r"used another version of protocol/health\.toml"),
        "protocol": ({"data": data | {"protocol_sha256": None}}, r"used another version of protocol/PROTOCOL\.md"),
    }
    for name, (changes, message) in spoilt.items():
        record = read_run(publish(root, f"baselines/20270101-000000-{name}", changes=changes))
        with pytest.raises(UserError, match=f"the run 20270101-000000-{name} {message}"):
            protocol.check_run(record, "baselines")


def test_a_change_only_takes_away_the_results_that_it_affects(root: Path) -> None:
    before = read_run(publish(root, "labels/20270101-000000-before"))
    deviate(root, "labels-rule.md", edit(root, "protocol/health.toml").replace("affects = []", 'affects = ["labels"]'))
    after = read_run(publish(root, "labels/20270102-000000-after"))
    protocol = Protocol(root)
    protocol.check_run(before, "baselines")
    protocol.check_run(after, "labels")
    with pytest.raises(UserError, match=r"another version of protocol/health\.toml: launch it again for labels"):
        protocol.check_run(before, "labels")


def test_the_protocol_says_in_words_what_the_code_decides() -> None:
    text = " ".join((PROTOCOL / "PROTOCOL.md").read_text(encoding="utf-8").split())
    _, *parts = text.split("## Las diez hipótesis")[1].split("### Qué lee cada una")[0].split("**H")
    assert len(parts) == len(HYPOTHESES)
    for (name, statement, expected, _), part in zip(HYPOTHESES, parts, strict=True):
        assert f"H{part}".startswith(f"{name}.** {statement}.")
        assert expected.lower() in part.lower()
