"""A file of splits that lets a bearing be on two sides does not load."""

from pathlib import Path

import pytest

from neurophm.config import UserError, fingerprint, read_toml
from neurophm.contracts.splits import Splits

TEXT = """
version = 1
tasks = { life = [{ name = "g1", train = ["a/1", "a/2"], validation = ["a/3"], test = ["a/4"] }] }
cuts = { "a/1" = 0.6 }
[pretraining]
train = ["b/1"]
validation = ["b/2"]
never = ["a/4"]
weights = { b = 0.75 }
"""


def test_a_correct_file_loads(tmp_path: Path) -> None:
    path = tmp_path / "splits.toml"
    path.write_text(TEXT)
    splits = read_toml(path, Splits)
    assert [fold.name for fold in splits.folds()] == ["g1"]
    assert fingerprint(splits) == fingerprint(read_toml(path, Splits))


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ('"a/3"', '"a/1"', r"two sides of the split: \['a/1'\]"),
        ('"b/1"', '"a/4"', r"two sides of the split: \['a/4'\]"),
        ('never = ["a/4"]', 'never = ["b/1"]', r"two sides of the split: \['b/1'\]"),
        ('"b/2"', '"a/4"', "a/4"),
        ('test = ["a/4"]', 'test = ["b/2"]', r"g1 scores bearings used for pretraining: \['b/2'\]"),
        ('test = ["a/4"]', 'test = ["a/4"], label_orders = [["a/1"]]', "not a permutation"),
        ("0.6", "1.0", "cuts.a/1: Input should be less than 1"),
    ],
)
def test_a_file_that_breaks_the_split_is_rejected(tmp_path: Path, old: str, new: str, message: str) -> None:
    path = tmp_path / "splits.toml"
    assert TEXT.count(old) == 1
    path.write_text(TEXT.replace(old, new))
    with pytest.raises(UserError, match=message):
        read_toml(path, Splits)
