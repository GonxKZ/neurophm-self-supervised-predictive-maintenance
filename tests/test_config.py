"""A configuration file is either valid or rejected with a message that says what is wrong and where."""

import re
from collections.abc import Callable
from pathlib import Path

import pytest

from neurophm.config import Choice, UserError, explaining, fingerprint, read_json, read_toml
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
        ("seeds = [-1]\n[experiment]\nname = 'demo'\n", r"seeds\.0: Input should be greater than or equal to 0"),
        ("seeds = [4294967296]\n[experiment]\nname = 'demo'\n", r"seeds\.0: Input should be less than 4294967296"),
        ("seeds = [3, 1, 3]\n[experiment]\nname = 'demo'\n", r"seeds: Value error, a seed is repeated: 3, 1, 3"),
    ],
    ids=[
        "unknown key",
        "value out of range",
        "nested value",
        "not a number",
        "not TOML",
        "negative seed",
        "seed that NumPy does not admit",
        "repeated seed",
    ],
)
def test_a_wrong_file_says_what_is_wrong_and_where(tmp_path: Path, text: str, message: str) -> None:
    with pytest.raises(UserError, match=message):
        read_toml(write(tmp_path, text), ExperimentFile)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (
            "seeds = ['0']\n[experiment]\nname = 'demo'\n",
            r"experiment\.toml: seeds\.0: Input should be a valid integer",
        ),
        (
            "seeds = [true]\n[experiment]\nname = 'demo'\n",
            r"experiment\.toml: seeds\.0: Input should be a valid integer",
        ),
        ("seeds = [0]\nminutes = '20'\n[experiment]\nname = 'demo'\n", r"minutes: Input should be a valid number"),
        ("seeds = [0]\nminutes = true\n[experiment]\nname = 'demo'\n", r"minutes: Input should be a valid number"),
    ],
)
def test_only_a_number_is_a_number(tmp_path: Path, text: str, message: str) -> None:
    with pytest.raises(UserError, match=message):
        read_toml(write(tmp_path, text), ExperimentFile)


def test_json_is_read_with_the_same_rules(tmp_path: Path) -> None:
    path = write(tmp_path, '{"experiment": {"name": "demo"}, "seeds": [0, 1], "minutes": 20}')
    assert read_json(path, ExperimentFile) == ExperimentFile(experiment=Choice(name="demo"), seeds=(0, 1), minutes=20.0)
    with pytest.raises(UserError, match=r"experiment\.toml: seeds\.0: Input should be a valid integer"):
        read_json(write(tmp_path, '{"experiment": {"name": "demo"}, "seeds": ["0"]}'), ExperimentFile)
    with pytest.raises(UserError, match=r"experiment\.toml: Invalid JSON"):
        read_json(write(tmp_path, "seeds = [0]"), ExperimentFile)


@pytest.mark.parametrize("read", [read_toml, read_json])
def test_a_file_that_cannot_be_read_is_named(
    tmp_path: Path, read: Callable[[Path, type[ExperimentFile]], ExperimentFile]
) -> None:
    with pytest.raises(UserError, match=r"nothing\.toml does not exist"):
        read(tmp_path / "nothing.toml", ExperimentFile)
    with pytest.raises(UserError, match=f"{re.escape(str(tmp_path))}: .*Is a directory"):
        read(tmp_path, ExperimentFile)
    (tmp_path / "binary").write_bytes(b"\xff\xfe")
    with pytest.raises(UserError, match=r"binary: "):
        read(tmp_path / "binary", ExperimentFile)


def test_a_message_from_another_part_also_gets_the_name() -> None:
    with pytest.raises(UserError, match=r"^the model: the speed is not known$"), explaining("the model"):
        raise UserError("the speed is not known")


def test_the_fingerprint_depends_on_the_content_and_not_on_the_order_of_the_keys() -> None:
    first = fingerprint({"a": 1, "b": {"c": [1.5, None], "d": "ñ"}})
    assert first == fingerprint({"b": {"d": "ñ", "c": [1.5, None]}, "a": 1})
    assert first != fingerprint({"a": 1, "b": {"c": [1.5, None], "d": "n"}})
    # sha256sum of {"a":1,"b":{"c":[1.5,null],"d":"\u00f1"}}: another value would orphan every stored run
    assert first == "b2bd74397db687db0e974325673665c454e0ecaefc635ddfd98254010c2f8e81"
