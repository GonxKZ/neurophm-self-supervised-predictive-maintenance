"""`neurophm convert`: from the original files to the common format, also when something is cut or was changed."""

import inspect
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from datasets.local_server import serving
from datasets.toy import CONTENT, add_toy
from neurophm.cli import main
from neurophm.components import load
from neurophm.config import UserError
from neurophm.datasets._store import Store


@pytest.fixture
def originals(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, add_component: Callable[..., None]) -> Path:
    """The folder where `neurophm download` leaves them, with the file already there."""
    monkeypatch.setenv("NEUROPHM_DATA", str(tmp_path))
    with serving() as server:
        add_toy(add_component, server)
    folder = tmp_path / "original" / "toy"
    folder.mkdir(parents=True)
    (folder / "toy.bin").write_bytes(CONTENT)
    return folder


def test_the_originals_become_the_common_format(
    originals: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["convert", "toy"]) == 0
    assert capsys.readouterr().out.splitlines() == [
        "trial  bearings  records  valid    minutes",
        "1             1        3      3        2.0",
        "2             1        3      2        2.0",
        str(tmp_path / "toy"),
    ]
    np.testing.assert_array_equal(Store("toy").signal(3).samples[0], np.frombuffer(CONTENT, np.uint8)[120:160])


def test_the_originals_can_be_in_another_folder(originals: Path, tmp_path: Path) -> None:
    elsewhere = originals.rename(tmp_path / "elsewhere")
    assert main(["convert", "toy", "--from", str(elsewhere)]) == 0
    assert not originals.exists(), "they are read where they are"
    assert len(Store("toy").table) == 6


def test_an_original_that_somebody_changed_is_never_opened(originals: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (originals / "toy.bin").write_bytes(CONTENT[::-1])
    assert main(["convert", "toy"]) == 1
    assert "toy.bin is not the published file: its SHA-256 is" in capsys.readouterr().err
    assert not (originals / "opened").exists()


def test_originals_that_are_missing_say_which_order_brings_them(
    originals: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (originals / "toy.bin").unlink()
    assert main(["convert", "toy"]) == 1
    assert "toy.bin does not exist; `neurophm download` brings it" in capsys.readouterr().err


def test_a_folder_that_cannot_be_written_is_named(
    originals: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "toy").write_bytes(b"a file with the name of the folder")
    assert main(["convert", "toy"]) == 1
    assert f"neurophm: {tmp_path / 'toy'}: " in capsys.readouterr().err


def test_a_conversion_that_is_cut_leaves_whole_trials_and_goes_on(originals: Path, tmp_path: Path) -> None:
    (originals / "cut").touch()
    assert main(["convert", "toy"]) == 130
    signals = tmp_path / "toy" / "signals"
    assert sorted(path.name for path in signals.iterdir()) == ["1.npy", "1.parquet"]
    with pytest.raises(UserError, match="no converted files"):
        Store("toy")
    before = (signals / "1.npy").stat().st_ino
    (originals / "cut").unlink()
    assert main(["convert", "toy"]) == 0
    assert (signals / "1.npy").stat().st_ino == before, "the first trial was not converted again"
    assert Store("toy").table["trial"].unique().sort().to_list() == ["1", "2"]


def test_when_the_code_or_the_originals_change_everything_is_converted_again(
    originals: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def matrix_after_converting() -> int:
        assert main(["convert", "toy"]) == 0
        return (tmp_path / "toy" / "signals" / "1.npy").stat().st_ino

    first = matrix_after_converting()
    whole = Store("toy").sha256
    assert matrix_after_converting() == first

    toy = vars(load("datasets", "toy"))["Toy"]
    module = Path(inspect.getfile(toy))
    module.write_text(f"{module.read_text()}\n# another version\n")
    second = matrix_after_converting()
    assert second != first
    assert Store("toy").sha256 == whole

    def another_list(source: object) -> tuple[()]:
        """The one of HUST and the one of UORED are in a file, so they can change and the code be the same."""
        return ()

    monkeypatch.setattr(toy, "files", another_list)
    assert matrix_after_converting() != second


def test_a_record_that_comes_twice_is_an_error(originals: Path) -> None:
    assert main(["convert", "toy"]) == 0
    with pytest.raises(ValueError, match="toy has the same record twice: trial 1, record 0, trial 2, record 0"):
        main(["convert", "toy", "--param", "copies=true"])  # with other parameters, nothing of before is used
    with pytest.raises(UserError, match="no converted files"):
        Store("toy")


def test_the_invented_bearings_need_no_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("NEUROPHM_DATA", str(tmp_path))
    params = [f"--param={size}" for size in ("bearings=2", "least_minutes=20", "most_minutes=30")]
    assert main(["convert", "synthetic", *params]) == 0
    assert len(capsys.readouterr().out.splitlines()) == 4
    assert Store("synthetic").bearings(["synthetic/1", "synthetic/2"]) == ["synthetic/1", "synthetic/2"]
