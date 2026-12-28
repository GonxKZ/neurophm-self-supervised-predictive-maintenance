"""`neurophm runs`: what there is in the folder of the runs."""

from pathlib import Path

import pytest

from neurophm.cli import main
from neurophm.config import Choice
from neurophm.contracts.runs import ExperimentFile
from neurophm.runs import open_run


@pytest.fixture(autouse=True)
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("NEUROPHM_RUNS", str(tmp_path / "runs"))
    return tmp_path / "runs"


def test_every_run_has_a_line_with_its_state(folder: Path, capsys: pytest.CaptureFixture[str]) -> None:
    file = ExperimentFile(experiment=Choice(name="toy"), seeds=(0,))
    with open_run(file, ("neurophm", "experiment", "configs/toy.toml")) as run:
        assert main(["runs"]) == 0
        assert capsys.readouterr().out.split()[-5:] == [
            run.directory.name,
            "running",
            "0:00:00",
            "experiment",
            "configs/toy.toml",
        ]
    (folder / "19990101-000000-old").mkdir()
    (folder / "19990101-000000-old" / "run.json").write_text("{}")
    assert main(["runs"]) == 0
    header, old, done = capsys.readouterr().out.splitlines()
    assert header.split() == ["run", "state", "time", "order"]
    assert old.split() == ["19990101-000000-old", "unreadable"]
    assert done.split() == [run.directory.name, "done", "0:00:00", "experiment", "configs/toy.toml"]


def test_an_empty_folder_says_where_it_looked(folder: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["runs"]) == 0
    assert capsys.readouterr().out == f"there are no runs in {folder}\n"
