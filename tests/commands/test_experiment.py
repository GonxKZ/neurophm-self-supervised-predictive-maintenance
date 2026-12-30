"""`neurophm experiment`: from a configuration file to a run, and what it answers when something is wrong."""

import signal
from collections.abc import Callable
from pathlib import Path

import pytest

from neurophm import runs
from neurophm.cli import main
from neurophm.contracts.runs import Code
from neurophm.runs import all_runs

TOY = '''"""One measure for each seed."""

import os
import signal

from neurophm.config import Strict, UserError
from neurophm.contracts.runs import Measure


class Params(Strict):
    value: float = 1.5
    trouble: str = ""


class Toy:
    def __init__(self, params):
        self.params = params

    def run(self, recorder):
        for seed in recorder.seeds:
            unit = f"toy/seed-{seed}"
            if recorder.finished(unit):
                continue
            recorder.measure(unit, [Measure("toy", seed, "bench", "toy/1", "mae_256", self.params.value)])
            if self.params.trouble == "stop":
                os.kill(os.getpid(), signal.SIGTERM)
            if self.params.trouble == "data":
                raise UserError("there are no converted files of 'ims'")
            if recorder.time_is_up():
                return


def build(params):
    return Toy(params)
'''


@pytest.fixture
def write(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, add_component: Callable[..., None]) -> Callable[[str], str]:
    """Writes a configuration for an experiment made for these tests, and returns its path."""
    monkeypatch.setenv("NEUROPHM_RUNS", str(tmp_path / "runs"))
    monkeypatch.setenv("HOME", str(tmp_path))
    add_component("experiments", "toy", TOY)

    def file(text: str) -> str:
        path = tmp_path / "toy.toml"
        path.write_text(text)
        return str(path)

    return file


def test_a_configuration_becomes_a_finished_run(
    write: Callable[[str], str], capsys: pytest.CaptureFixture[str]
) -> None:
    order = ["experiment", write('seeds = [0, 4]\nexperiment = { name = "toy" }')]
    assert main(order) == 0
    folder = Path(capsys.readouterr().out.strip())  # the only thing in the standard output, so a script can use it
    assert (folder / "measures.csv").read_text().splitlines()[1:] == [
        "toy,0,bench,toy/1,mae_256,1.5,0,0,",
        "toy,4,bench,toy/1,mae_256,1.5,0,0,",
    ]
    ((directory, record),) = all_runs()
    assert directory == folder
    assert record is not None
    assert record.status == "done"
    assert record.command == ("neurophm", "experiment", "~/toy.toml")
    assert record.config["experiment"] == {"name": "toy", "params": {"value": 1.5, "trouble": ""}}  # with the defaults


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ('seeds = [0]\nseed = 1\nexperiment = { name = "toy" }', "toy.toml: seed: Extra inputs are not permitted"),
        ('seeds = [0]\nexperiment = { name = "toys" }', "unknown experiments 'toys'; available: "),
        (
            'seeds = [0]\nexperiment = { name = "toy", params = { valu = 1 } }',
            "experiments/toy: valu: Extra inputs are not permitted",
        ),
        ('experiment = { name = "toy" }', "toy.toml: seeds: Field required"),
        ("seeds = [", "toy.toml: "),
    ],
)
def test_a_mistake_in_the_file_is_explained_before_anything_runs(
    write: Callable[[str], str], text: str, message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["experiment", write(text)]) == 1
    captured = capsys.readouterr()
    assert captured.err.startswith("neurophm: ")
    assert message in captured.err
    assert "Traceback" not in captured.err
    assert (captured.out, all_runs()) == ("", [])


def test_a_file_that_is_not_there_is_explained(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["experiment", "configs/nothing.toml"]) == 1
    assert capsys.readouterr().err == "neurophm: configs/nothing.toml does not exist\n"


def test_data_that_are_missing_are_explained_and_the_run_fails(
    write: Callable[[str], str], capsys: pytest.CaptureFixture[str]
) -> None:
    text = 'seeds = [0]\nexperiment = { name = "toy", params = { trouble = "data" } }'
    assert main(["experiment", write(text)]) == 1
    assert "neurophm: there are no converted files of 'ims'\n" in capsys.readouterr().err
    assert [record and record.status for _, record in all_runs()] == ["failed"]


def test_a_turn_that_ends_asks_to_be_repeated(write: Callable[[str], str]) -> None:
    order = ["experiment", write('seeds = [0, 1, 2]\nminutes = 1e-9\nexperiment = { name = "toy" }')]
    codes = [main(order) for _ in range(4)]
    assert codes == [75, 75, 75, 0]  # each turn does one unit, and the last one sees that nothing is left
    ((directory, record),) = all_runs()
    assert record is not None
    assert (record.status, record.time.resumed) == ("done", 3)
    assert len((directory / "measures.csv").read_text().splitlines()) == 4


@pytest.mark.parametrize("dirty", [True, False])
def test_a_run_with_unsaved_changes_says_at_the_start_that_no_table_will_take_it(
    write: Callable[[str], str], monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, dirty: bool
) -> None:
    code = Code(commit="a" * 40, dirty=dirty, lock_sha256=None, source_sha256="0" * 64)
    monkeypatch.setattr(runs, "_code", lambda: code)
    assert main(["experiment", write('seeds = [0]\nexperiment = { name = "toy" }')]) == 0
    assert ("there are changes that are not in Git" in caplog.text) == dirty


def test_a_request_to_stop_closes_the_run(write: Callable[[str], str], capsys: pytest.CaptureFixture[str]) -> None:
    before = signal.getsignal(signal.SIGTERM)
    text = 'seeds = [0, 1]\nexperiment = { name = "toy", params = { trouble = "stop" } }'
    assert main(["experiment", write(text)]) == 130
    assert "neurophm: interrupted" in capsys.readouterr().err
    ((directory, record),) = all_runs()
    assert record is not None
    assert record.status == "interrupted"
    assert (directory / "units" / "toy" / "seed-0.csv").is_file()
    assert signal.getsignal(signal.SIGTERM) == before
