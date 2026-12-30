"""An exported model is only used if it is the one that was exported and still gives the same answer."""

import json
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from neurophm.config import UserError
from neurophm.contracts.assessment import Assessment, QualityReport
from neurophm.contracts.bundle import AnomalyPart, Domain, LifeMember, LifePart, LinearHead, Manifest, SelfTest
from neurophm.contracts.health import HealthRule
from neurophm.files import sha256_of
from neurophm.serving.bundle import Bundle, Example, save_bundle
from neurophm.signal.definition import signal_version
from support import wearing, without_extras

START = datetime(2026, 1, 1, tzinfo=UTC)


def head(*bias: float) -> LinearHead:
    """Two hours less for each tenth of level."""
    slopes = tuple((-3.0,) for _ in bias)
    return LinearHead(columns=("level",), centre=(0.1,), scale=(1.0,), weights=slopes, bias=bias)


MANIFEST = Manifest(
    name="toy",
    version="1",
    created_at=START,
    licence="MIT",
    trained_on=("toy/1", "toy/2"),
    signal_version=signal_version(),
    health=HealthRule(),
    domain=Domain(least_rate_hz=1, least_seconds=1),
    life=LifePart(
        point=head(4, 5, 6),
        members=tuple(LifeMember(head=head(4, 5, 6), margins=(m,)) for m in (0.1, 0.2, 0.3, 0.4)),
        miscoverage=0.2,
        reaction_minutes=30,
    ),
    files={},
    self_test=SelfTest(history="history.json", expected="expected.json"),
)


@pytest.fixture
def example() -> Example:
    past = wearing().until(80)
    past.rms[30, 1] = np.nan  # a sensor that failed once
    return Example.of(
        past,
        installation_id="pump-1",
        acquired_at=[START + timedelta(minutes=float(minute)) for minute in past.minutes],
        quality=QualityReport(usable=True),
        signal_sha256="0" * 64,
    )


@pytest.fixture
def folder(tmp_path: Path, example: Example) -> Path:
    save_bundle(tmp_path / "model", MANIFEST, example)
    return tmp_path / "model"


def test_a_model_is_read_as_it_was_exported(folder: Path, example: Example) -> None:
    bundle = Bundle.load(folder)
    assert bundle.manifest.model_copy(update={"files": {}}) == MANIFEST
    assert sorted(bundle.manifest.files) == ["expected.json", "history.json"]
    expected = Assessment.model_validate_json((folder / "expected.json").read_bytes())
    assert example.answer(bundle) == expected
    assert expected.remaining_life.status == "ok"


def test_the_stored_history_is_the_same_history(folder: Path, example: Example) -> None:
    stored = Example.model_validate_json((folder / "history.json").read_bytes())
    assert stored == example
    past = wearing().until(80)
    np.testing.assert_array_equal(stored.history().inputs, past.inputs)
    assert stored.history().inputs.dtype == np.float32
    assert np.isnan(stored.history().rms[30, 1])


def change(folder: Path, name: str, edit: Callable[[dict[str, object]], None], *, sign: bool) -> None:
    """Edits a JSON file of the model. With `sign`, the manifest also gets its new fingerprint."""
    content = json.loads((folder / name).read_text())
    edit(content)
    (folder / name).write_text(json.dumps(content))
    if sign:
        manifest = json.loads((folder / "manifest.json").read_text())
        manifest["files"][name] = sha256_of(folder / name)
        (folder / "manifest.json").write_text(json.dumps(manifest))


def hours(answer: dict[str, object], value: float) -> None:
    life = answer["remaining_life"]
    assert isinstance(life, dict)
    life["median_h"] = value


def test_a_file_that_somebody_changed_is_rejected(folder: Path) -> None:
    change(folder, "expected.json", lambda answer: hours(answer, 1.0), sign=False)
    with pytest.raises(UserError, match=r"model/expected\.json: this is not the file that was exported"):
        Bundle.load(folder)


def test_a_model_that_answers_something_else_is_rejected(folder: Path) -> None:
    change(folder, "expected.json", lambda answer: hours(answer, 1.0), sign=True)
    with pytest.raises(UserError, match=r"model/manifest\.json: remaining_life\.median_h is .*, and it should be 1\.0"):
        Bundle.load(folder)


def test_the_last_digits_of_another_processor_do_not_matter(folder: Path) -> None:
    def nudge(answer: dict[str, object]) -> None:
        life = answer["remaining_life"]
        assert isinstance(life, dict)
        life["median_h"] *= 1 + 1e-9

    change(folder, "expected.json", nudge, sign=True)
    Bundle.load(folder)


def test_another_version_of_the_application_can_read_it(folder: Path) -> None:
    def older(answer: dict[str, object]) -> None:
        versions = answer["versions"]
        assert isinstance(versions, dict)
        versions["application"] = "0.0.1"

    change(folder, "expected.json", older, sign=True)
    Bundle.load(folder)


@pytest.mark.parametrize("name", ["manifest.json", "history.json"])
def test_a_file_that_is_missing_is_named(folder: Path, name: str) -> None:
    (folder / name).unlink()
    with pytest.raises(UserError, match=rf"{name} does not exist"):
        Bundle.load(folder)


def test_a_model_made_with_another_definition_of_the_signal_is_rejected(folder: Path) -> None:
    change(folder, "manifest.json", lambda manifest: manifest.update(signal_version="f" * 64), sign=False)
    with pytest.raises(UserError, match="was made with another definition of the signal"):
        Bundle.load(folder)


def test_a_manifest_that_does_not_follow_the_contract_is_explained(folder: Path) -> None:
    change(folder, "manifest.json", lambda manifest: manifest.update(extra=1), sign=False)
    with pytest.raises(UserError, match=r"manifest.json: extra: Extra inputs are not permitted"):
        Bundle.load(folder)


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_a_model_has_no_number_that_is_not_finite(folder: Path, value: float) -> None:
    def spoil(manifest: dict[str, object]) -> None:
        life = manifest["life"]
        assert isinstance(life, dict)
        life["point"]["bias"][1] = value

    change(folder, "manifest.json", spoil, sign=False)
    with pytest.raises(UserError, match=r"manifest.json: life.point.bias.1: Input should be a finite number"):
        Bundle.load(folder)


def life_of(manifest: dict[str, Any]) -> dict[str, Any]:
    return manifest["life"]


def shorter_row(history: dict[str, Any]) -> None:
    history["rms"][3] = history["rms"][3][:1]


def rows_cut_in_two(history: dict[str, Any]) -> None:
    history["rms"] = [[value] for row in history["rms"] for value in row]


def row_without_inputs(history: dict[str, Any]) -> None:
    history["inputs"][3] = []


def minutes_that_go_back(history: dict[str, Any]) -> None:
    history["minutes"][5] = 0


def record_without_a_time(history: dict[str, Any]) -> None:
    del history["acquired_at"][0]


def nothing_recorded(history: dict[str, Any]) -> None:
    history.update(acquired_at=[], minutes=[], rms=[], inputs=[])


def number_as_text(history: dict[str, Any]) -> None:
    history["minutes"][5] = "5"


def unknown_column(manifest: dict[str, Any]) -> None:
    life_of(manifest)["members"][1]["head"]["columns"] = ["pressure"]


def head_without_columns(manifest: dict[str, Any]) -> None:
    life_of(manifest)["point"].update(columns=[], centre=[], scale=[], weights=[[], [], []])


def head_without_outputs(manifest: dict[str, Any]) -> None:
    life_of(manifest)["members"][1]["head"].update(weights=[], bias=[])


def huge_weights(manifest: dict[str, Any]) -> None:
    life_of(manifest)["point"]["weights"] = [[-1e300], [1e300], [1e300]]


def name_that_no_disk_admits(manifest: dict[str, Any]) -> None:
    manifest["files"]["x" * 300] = "0" * 64


@pytest.mark.parametrize(
    ("name", "damage", "message"),
    [
        ("history.json", shorter_row, r"model/history\.json: .*'rms' has rows of different lengths"),
        ("history.json", rows_cut_in_two, r"model/history\.json: .*toy/0: the records do not match"),
        ("history.json", row_without_inputs, r"model/history\.json: .*'inputs' has rows of different lengths"),
        ("history.json", minutes_that_go_back, r"model/history\.json: .*minutes of its records do not grow: 4\.0"),
        ("history.json", record_without_a_time, r"model/history\.json: .*79 times for 80 records"),
        ("history.json", nothing_recorded, r"model/history\.json: .*minutes: Tuple should have at least 1 item"),
        ("history.json", number_as_text, r"model/history\.json: minutes\.5: Input should be a valid number"),
        ("manifest.json", unknown_column, r"self-test of .*model/manifest\.json: .*needs the column 'pressure'"),
        ("manifest.json", head_without_columns, r"model/manifest\.json: life\.point\.columns: .*at least 1 item"),
        ("manifest.json", head_without_outputs, r"model/manifest\.json: life\.members\.1\.head\.bias: .*at least 1"),
        ("manifest.json", huge_weights, r"self-test of .*model/manifest\.json: \w+: Input should be a finite number"),
        ("manifest.json", name_that_no_disk_admits, r"model/x{300}: .*File name too long"),
    ],
)
def test_a_damaged_model_is_rejected_with_the_name_of_the_file(
    folder: Path, name: str, damage: Callable[[dict[str, Any]], None], message: str
) -> None:
    change(folder, name, damage, sign=name != "manifest.json")
    with pytest.raises(UserError, match=message):
        Bundle.load(folder)


def test_a_model_is_a_folder(folder: Path) -> None:
    with pytest.raises(UserError, match=r"history\.json/manifest\.json: .*Not a directory"):
        Bundle.load(folder / "history.json")


@pytest.mark.parametrize("name", ["../history.json", "/etc/hostname", "a/../../b"])
def test_a_manifest_cannot_name_a_file_outside_its_folder(folder: Path, name: str) -> None:
    change(folder, "manifest.json", lambda manifest: manifest.update(files={name: "0" * 64}), sign=False)
    with pytest.raises(UserError, match="names a file outside its folder"):
        Bundle.load(folder)


def test_the_files_that_the_model_reads_have_to_be_in_the_list(folder: Path) -> None:
    def forget(manifest: dict[str, object]) -> None:
        files = manifest["files"]
        assert isinstance(files, dict)
        del files["history.json"]

    change(folder, "manifest.json", forget, sign=False)
    with pytest.raises(UserError, match=r"does not list history\.json"):
        Bundle.load(folder)


def test_a_part_that_this_version_cannot_use_is_not_ignored(tmp_path: Path, example: Example) -> None:
    more = MANIFEST.model_copy(update={"anomaly": AnomalyPart(head=head(1), prevalence=0.5)})
    with pytest.raises(UserError, match="this version cannot use its part 'anomaly'"):
        save_bundle(tmp_path / "model", more, example)


@pytest.mark.parametrize(
    ("wrong", "message"),
    [
        ({"point": head(4, 5)}, "three quantiles"),
        ({"point": head(4, 5, 6).model_copy(update={"relative": False})}, "relative to the healthy start"),
        (
            {"members": [LifeMember(head=head(4).model_copy(update={"relative": False}), margins=(0.1,))]},
            "relative to the healthy start",
        ),
    ],
)
def test_the_life_of_a_bearing_is_read_from_its_trajectory(wrong: dict[str, object], message: str) -> None:
    assert MANIFEST.life is not None
    parts = {name: getattr(MANIFEST.life, name) for name in LifePart.model_fields}
    LifePart.model_validate(parts)
    with pytest.raises(ValueError, match=message):
        LifePart.model_validate({**parts, **wrong})


def test_it_works_where_pytorch_is_not_installed(folder: Path) -> None:
    code = "from neurophm.serving.bundle import *; print(Bundle.load(Path(sys.argv[1])).manifest.name)"
    done = without_extras(code, str(folder))
    assert (done.stdout, done.stderr) == ("toy\n", "")
