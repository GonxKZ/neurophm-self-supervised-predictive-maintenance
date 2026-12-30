"""`neurophm runs`: what there is in the folder of the runs, and how one of them becomes the source of a table."""

from pathlib import Path

import pytest

from evaluation.published import repository
from neurophm import runs
from neurophm.cli import main
from neurophm.config import Choice
from neurophm.contracts.runs import Code, ExperimentFile, Measure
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


FILE = ExperimentFile(experiment=Choice(name="toy"), seeds=(0,))
ORDER = ("neurophm", "experiment", "configs/toy.toml")


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The current folder, where the protocol is, and a commit without unsaved changes wherever this runs."""
    monkeypatch.chdir(repository(tmp_path))
    save(monkeypatch, dirty=False)
    return tmp_path


def save(monkeypatch: pytest.MonkeyPatch, *, dirty: bool) -> None:
    code = Code(commit="a" * 40, dirty=dirty, lock_sha256=None, source_sha256="0" * 64)
    monkeypatch.setattr(runs, "_code", lambda: code)


def launch(name: str = "toy") -> str:
    with open_run(FILE, (*ORDER, name)) as run:
        run.measure("line/seed-0", [Measure("line", 0, "bench/a", "toy/1", "mae_256", 1.0)])
    return run.directory.name


def test_a_finished_run_is_copied_to_its_topic(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    name = launch()
    assert main(["runs", "publish", name, "results/baselines"]) == 0
    assert capsys.readouterr().out == f"results/baselines/{name}\n"
    assert (root / "results" / "baselines" / name / "measures.csv").is_file()
    assert main(["runs", "publish", name, "results/baselines"]) == 1
    assert capsys.readouterr().err == f"neurophm: results/baselines/{name} is already there\n"


def test_a_run_that_cannot_back_a_table_is_not_copied(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def refused(name: str, folder: str = "results/baselines") -> str:
        assert main(["runs", "publish", name, folder]) == 1
        assert not (root / "results").exists()
        return capsys.readouterr().err

    good = launch()
    assert "docs is not a folder of results/" in refused(good, "docs")
    assert "results is not a folder of results/" in refused(good, "results")
    assert "nothing/run.json does not exist" in refused("nothing")
    save(monkeypatch, dirty=True)
    assert "had changes that are not in Git" in refused(launch())
    save(monkeypatch, dirty=False)
    (root / "protocol" / "health.toml").write_text("version = 1\n")
    assert "protocol/health.toml is frozen, and it has changed" in refused(good)
