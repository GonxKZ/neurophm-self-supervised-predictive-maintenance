"""A configuration file is either valid or rejected with a message that says what is wrong and where."""

from pathlib import Path

import pytest

from neurophm.config import Choice, UserError, fingerprint, read_toml
from neurophm.contracts.runs import ExperimentFile


def write(folder: Path, text: str) -> Path:
    path = folder / "experiment.toml"
    path.write_text(text)
    return path


def test_a_valid_file_gives_a_typed_object(tmp_path: Path) -> None:
    path = write(tmp_path, "seeds = [0, 1]\nminutes = 20\n[experiment]\nname = 'demo'\nparams = { bearings = 8 }\n")
    file = read_toml(path, ExperimentFile)
    assert file == ExperimentFile(experiment=Choice(name="demo", params={"bearings": 8}), seeds=(0, 1), minutes=20.0)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("seeds = [0]\nsteps = 3\n[experiment]\nname = 'demo'\n", r"experiment\.toml: steps: Extra inputs"),
        ("seeds = []\n[experiment]\nname = 'demo'\n", r"experiment\.toml: seeds: Tuple should have at least 1 item"),
        ("seeds = [0]\n[experiment]\nname = 'De mo'\n", r"experiment\.toml: experiment\.name: String should match"),
        ("seeds = [0]\n[experiment]\nname = 'demo'\nparams.a = nan\n", r"params\.a\S*: Input should be a finite"),
        ("seeds = [0]\nminutes = = 3\n", r"experiment\.toml: Invalid value \(at line 2, column 11\)"),
    ],
    ids=["unknown key", "value out of range", "nested value", "not a number", "not TOML"],
)
def test_a_wrong_file_says_what_is_wrong_and_where(tmp_path: Path, text: str, message: str) -> None:
    with pytest.raises(UserError, match=message):
        read_toml(write(tmp_path, text), ExperimentFile)


def test_a_file_that_is_missing_is_named(tmp_path: Path) -> None:
    with pytest.raises(UserError, match=r"nothing\.toml.*does not exist"):
        read_toml(tmp_path / "nothing.toml", ExperimentFile)


def test_the_fingerprint_depends_on_the_content_and_not_on_the_order_of_the_keys() -> None:
    first = fingerprint({"a": 1, "b": {"c": [1.5, None], "d": "ñ"}})
    assert first == fingerprint({"b": {"d": "ñ", "c": [1.5, None]}, "a": 1})
    assert first != fingerprint({"a": 1, "b": {"c": [1.5, None], "d": "n"}})
    # sha256sum of {"a":1,"b":{"c":[1.5,null],"d":"\u00f1"}}: another value would orphan every stored run
    assert first == "b2bd74397db687db0e974325673665c454e0ecaefc635ddfd98254010c2f8e81"
