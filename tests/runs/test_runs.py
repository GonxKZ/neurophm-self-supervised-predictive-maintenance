"""What a run leaves on disk, also when it is cut."""

import gzip
import json
import os
import signal
import subprocess
import sys
from collections.abc import Generator, Iterator
from contextlib import contextmanager, suppress
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType

import pytest

from neurophm import runs
from neurophm.config import Choice, UserError
from neurophm.contracts.runs import ExperimentFile, Measure, Recorder
from neurophm.runs import Run, all_runs, open_run

FILE = ExperimentFile(experiment=Choice(name="two_steps", params={"size": 3}), seeds=(0, 1))
ORDER = ("neurophm", "experiment", "configs/toy.toml")


@pytest.fixture(autouse=True)
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("NEUROPHM_RUNS", str(tmp_path / "runs"))
    return tmp_path / "runs"


def rows(value: float) -> list[Measure]:
    return [Measure("toy", 0, "bench/a", name, "mae_256", value / k) for k, name in ((1, "toy/1"), (3, "toy/2"))]


def work(run: Run) -> None:
    """Two units. The names are in the opposite order of the alphabet."""
    for unit, value in (("line/seed-1", 2.5), ("line/seed-0", 1.0)):
        if not run.finished(unit):
            run.log(unit, 1, {"loss": value})
            run.measure(unit, rows(value))


@contextmanager
def cut() -> Generator[Run]:
    """A run that somebody stops with Ctrl-C at the end of the block."""
    with suppress(KeyboardInterrupt), open_run(FILE, ORDER) as run:
        yield run
        raise KeyboardInterrupt


MEASURES = """\
method,seed,split,bearing,metric,value,labels,draw,setting
toy,0,bench/a,toy/1,mae_256,1.0,0,0,
toy,0,bench/a,toy/2,mae_256,0.3333333333333333,0,0,
toy,0,bench/a,toy/1,mae_256,2.5,0,0,
toy,0,bench/a,toy/2,mae_256,0.8333333333333334,0,0,
"""


def test_a_finished_run_is_a_folder_of_text(folder: Path) -> None:
    with open_run(FILE, ORDER) as run:
        assert isinstance(run, Recorder)
        assert runs.read_run(run.directory).status == "running"
        work(run)
    record = runs.read_run(run.directory)
    assert run.directory == folder / record.id
    assert record.id.endswith("-two-steps")
    assert (record.status, record.command, record.seeds) == ("done", ORDER, (0, 1))
    assert record.time.finished_at is not None
    assert record.time.finished_at >= record.time.started_at
    assert (run.directory / "measures.csv").read_text() == MEASURES
    lines = [json.loads(line) for line in (run.directory / "metrics.jsonl").read_text().splitlines()]
    assert lines == [
        {"unit": "line/seed-1", "step": 1, "loss": 2.5},
        {"unit": "line/seed-0", "step": 1, "loss": 1.0},
    ]


def test_the_measures_do_not_depend_on_the_order_of_the_units() -> None:
    units = [f"{name}/seed-{seed}" for name in ("line", "autoencoder") for seed in (2, 0, 3, 1)]
    with open_run(FILE, ORDER) as run:
        for unit in units:
            run.measure(unit, [Measure(unit, 0, "bench/a", "toy/1", "mae_256", 1.0)])
    written = [line.split(",")[0] for line in (run.directory / "measures.csv").read_text().splitlines()[1:]]
    assert written == sorted(units)


def test_every_new_run_has_its_own_folder(folder: Path) -> None:
    directories: set[Path] = set()
    for _ in range(3):
        with open_run(FILE, ORDER) as run:
            work(run)
        directories.add(run.directory)
    assert len(directories) == 3  # a finished run is never touched again, even within the same second
    assert {(directory / "measures.csv").read_text() for directory in directories} == {MEASURES}


def test_a_run_that_is_repeated_after_its_turn_goes_on_where_it_was() -> None:
    short = FILE.model_copy(update={"minutes": 1e-9})
    with open_run(short, ORDER) as first:
        first.measure("line/seed-1", rows(2.5))
        assert first.time_is_up()
    assert runs.read_run(first.directory).status == "interrupted"
    assert runs.read_run(first.directory).time.finished_at is None
    with open_run(short, ORDER) as second:
        assert second.directory == first.directory
        assert second.finished("line/seed-1")
        assert not second.finished("line/seed-0")
        work(second)
    record = runs.read_run(second.directory)
    assert record.status == "done"
    assert record.time.resumed == 1
    assert (second.directory / "measures.csv").read_text() == MEASURES


def test_a_run_goes_on_with_turns_of_another_length() -> None:
    """It changes no measure. run.json does not keep it: it could only tell that of the first turn."""
    with open_run(FILE.model_copy(update={"minutes": 1e-9}), ORDER) as first:
        assert first.time_is_up()
    with open_run(FILE.model_copy(update={"minutes": 60}), ORDER) as second:
        assert second.directory == first.directory
        assert not second.time_is_up()
    assert "minutes" not in second.record.config


def test_without_a_turn_the_time_is_never_up() -> None:
    with open_run(FILE, ORDER) as run:
        assert not run.time_is_up()


@pytest.mark.parametrize(
    ("error", "status"), [(KeyboardInterrupt, "interrupted"), (UserError, "failed"), (ZeroDivisionError, "failed")]
)
def test_a_run_that_does_not_reach_its_end_says_how_it_stopped_and_can_go_on(
    error: type[BaseException], status: str
) -> None:
    def stop() -> None:
        with open_run(FILE, ORDER) as run:
            run.measure("line/seed-1", rows(2.5))
            raise error

    with pytest.raises(error):
        stop()
    (_, record), *others = all_runs()
    assert record is not None
    assert (record.status, others) == (status, [])
    with open_run(FILE, ORDER) as run:
        assert run.finished("line/seed-1")


def test_another_configuration_or_another_code_starts_another_run(monkeypatch: pytest.MonkeyPatch) -> None:
    with cut() as before:
        pass
    with open_run(FILE.model_copy(update={"seeds": (0,)}), ORDER) as other:
        assert other.directory != before.directory
    monkeypatch.setattr(runs, "_fingerprint_of_the_code", lambda: "f" * 64)
    with open_run(FILE, ORDER) as changed:
        assert changed.directory != before.directory


def rewrite(directory: Path, part: str, **values: object) -> None:
    """Leaves run.json as if the first turn had been launched with something else."""
    path = directory / "run.json"
    record = json.loads(path.read_text())
    record[part] |= values
    path.write_text(json.dumps(record))
    runs.read_run(directory)  # it is still a run


@pytest.mark.parametrize(
    ("part", "field", "value"),
    [
        ("code", "commit", "0" * 40),
        ("code", "lock_sha256", "0" * 64),
        ("code", "source_sha256", "0" * 64),
        ("data", "splits_sha256", "0" * 64),
        ("data", "health_sha256", "0" * 64),
        ("data", "protocol_sha256", "0" * 64),
        ("data", "signal_version", "0" * 64),
        ("environment", "python", "3.0.0"),
        ("environment", "cpu", "another"),
        ("environment", "torch", "2.0.0"),
        ("environment", "backend", "native"),
    ],
)
def test_a_run_does_not_go_on_with_something_else(part: str, field: str, value: str) -> None:
    """Its run.json would keep on saying what the first turn used."""
    with cut() as before:
        pass
    rewrite(before.directory, part, **{field: value})
    with open_run(FILE, ORDER) as other:
        assert other.directory != before.directory


def test_a_run_goes_on_although_it_used_the_gpu_or_had_unsaved_changes() -> None:
    """The GPU is noted when a turn ends, so nobody knows it when the next one begins."""
    with cut() as before:
        pass
    rewrite(before.directory, "environment", gpu="a card", cuda="12.8", precision="bfloat16")
    rewrite(before.directory, "code", dirty=not before.record.code.dirty)
    with open_run(FILE, ORDER) as again:
        assert again.directory == before.directory


LONG = """
import sys, time
from neurophm.contracts.runs import ExperimentFile, Measure
from neurophm.runs import open_run
with open_run(ExperimentFile.model_validate_json(sys.argv[1]), sys.argv[2:]) as run:
    bearings = {"toy/1": 2.5, "toy/2": 2.5 / 3}
    run.measure("line/seed-1", [Measure("toy", 0, "bench/a", name, "mae_256", bearings[name]) for name in bearings])
    run.log("line/seed-0", 1, {"loss": 7.0})
    print(run.directory.name, flush=True)
    time.sleep(600)
"""


@pytest.fixture
def alive() -> Iterator[tuple[subprocess.Popen[str], str]]:
    """Another process in the middle of a run."""
    order = [sys.executable, "-c", LONG, FILE.model_dump_json(), *ORDER]
    process = subprocess.Popen(order, stdout=subprocess.PIPE, text=True)
    assert process.stdout is not None
    yield process, process.stdout.readline().strip()
    process.kill()
    process.wait()
    process.stdout.close()


def test_a_process_that_dies_leaves_a_run_that_can_go_on(alive: tuple[subprocess.Popen[str], str]) -> None:
    process, name = alive
    assert [(directory.name, record and record.status) for directory, record in all_runs()] == [(name, "running")]
    process.send_signal(signal.SIGKILL)
    process.wait()
    assert [(directory.name, record and record.status) for directory, record in all_runs()] == [(name, "interrupted")]
    with open_run(FILE, ORDER) as run:
        assert run.directory.name == name
        work(run)
    assert (run.directory / "measures.csv").read_text() == MEASURES
    lines = [json.loads(line) for line in (run.directory / "metrics.jsonl").read_text().splitlines()]
    assert lines == [{"unit": "line/seed-0", "step": 1, "loss": 1.0}]  # the step was repeated, and the last one counts


def test_a_run_that_ends_while_the_runs_are_listed_keeps_its_end(monkeypatch: pytest.MonkeyPatch) -> None:
    """The list is read first, and the lock of a run is free as soon as it ends."""
    run = open_run(FILE, ORDER)
    take = vars(runs)["_take"]

    def end_before_it(directory: Path) -> int | None:
        with run:
            work(run)
        return take(directory)

    monkeypatch.setattr(runs, "_take", end_before_it)
    assert all_runs() == [(run.directory, run.record)]
    assert run.record.status == "done"
    assert runs.read_run(run.directory) == run.record


def test_a_run_that_ends_before_its_lock_is_free_is_not_opened_again(monkeypatch: pytest.MonkeyPatch) -> None:
    """What was read of it before having the lock says that there is still something to do."""
    with cut() as before:
        pass
    take = vars(runs)["_take"]

    def end_before_it(directory: Path, patience: float = 0.0) -> int | None:
        monkeypatch.setattr(runs, "_take", take)
        with open_run(FILE, ORDER) as other:
            assert other.directory == directory
            work(other)
        return take(directory, patience)

    monkeypatch.setattr(runs, "_take", end_before_it)
    with open_run(FILE, ORDER) as run:
        assert run.directory != before.directory
    record = runs.read_run(before.directory)
    assert (record.status, record.time.resumed) == ("done", 1)


@pytest.mark.parametrize("kind", ["link", "file", "closed"])
def test_a_folder_of_the_runs_that_cannot_be_is_explained(folder: Path, kind: str) -> None:
    """A link that leads nowhere, such as one to a disk that is not mounted, a file, and a folder of somebody else."""
    if kind == "link":
        folder.symlink_to("nowhere/at/all")
    elif kind == "file":
        folder.write_text("")
    elif os.geteuid() == 0:
        pytest.skip("root can write in every folder")
    else:
        folder.mkdir(mode=0o500)
    reason = "Permission denied" if kind == "closed" else "File exists"
    with pytest.raises(UserError, match=f"the folder of the runs, {folder}: .*{reason}"):
        open_run(FILE, ORDER)


def test_two_processes_never_share_a_run(alive: tuple[subprocess.Popen[str], str]) -> None:
    with open_run(FILE, ORDER) as run:
        assert run.directory.name != alive[1]


def test_a_unit_is_written_whole_or_not_at_all() -> None:
    def broken() -> Iterator[Measure]:
        yield rows(1.0)[0]
        raise ZeroDivisionError

    with open_run(FILE, ORDER) as run:
        with pytest.raises(ZeroDivisionError):
            run.measure("line/seed-0", broken())
        assert not run.finished("line/seed-0")
        run.measure("line/seed-0", [])  # a unit may only prepare something for the next one
        assert run.finished("line/seed-0")
        with pytest.raises(ValueError, match="line/seed-0 was already finished"):
            run.measure("line/seed-0", rows(1.0))


@pytest.mark.parametrize("name", ["", "../up", "/root", "a//b", "a/../b", "Upper", "a b", "a/"])
def test_the_name_of_a_unit_cannot_leave_the_folder(name: str) -> None:
    with open_run(FILE, ORDER) as run, pytest.raises(ValueError, match="invalid unit name"):
        run.measure(name, [])


def test_the_data_cannot_change_in_the_middle_of_a_run() -> None:
    with cut() as run:
        run.uses("ims", "a" * 64)
        run.uses("ims", "a" * 64)
    assert runs.read_run(run.directory).data.inputs == {"ims": "a" * 64}
    with open_run(FILE, ORDER) as again, pytest.raises(UserError, match=r"ims has changed since .* started"):
        again.uses("ims", "b" * 64)


def test_an_artifact_is_a_file_of_the_run_with_its_fingerprint(tmp_path: Path) -> None:
    with open_run(FILE, ORDER) as run:
        inside = run.directory / "model" / "abc"
        inside.parent.mkdir()
        inside.write_bytes(b"abc")
        run.artifact(inside)
        (tmp_path / "outside").write_bytes(b"abc")
        with pytest.raises(ValueError, match="outside is not in the folder of the run"):
            run.artifact(tmp_path / "outside")
    assert runs.read_run(run.directory).artifacts == {
        "model/abc": "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    }


def test_a_line_that_a_cut_left_half_way_does_not_spoil_the_next_one() -> None:
    with cut() as run:
        run.log("line/seed-0", 1, {"loss": 3.0})
        run.log("line/seed-0", 2, {"loss": float("nan")})
    metrics = run.directory / "metrics.jsonl"
    with metrics.open("a") as file:
        file.write('{"unit": "line/se')
    with open_run(FILE, ORDER) as again:
        again.log("line/seed-0", 3, {"loss": 1.0})
    assert [json.loads(line) for line in metrics.read_text().splitlines()] == [
        {"unit": "line/seed-0", "step": 1, "loss": 3.0},
        {"unit": "line/seed-0", "step": 2, "loss": None},  # JSON has no NaN
        {"unit": "line/seed-0", "step": 3, "loss": 1.0},
    ]


def test_a_run_knows_the_code_the_data_and_the_machine() -> None:
    with open_run(FILE, ORDER) as run:
        pass
    record = runs.read_run(run.directory)
    root = Path(__file__).parents[2]
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()  # noqa: S607
    assert record.code.commit == head
    assert record.code.lock_sha256 == runs.sha256_of(root / "uv.lock")
    assert record.data.splits_sha256 == runs.sha256_of(root / "protocol" / "splits.toml")
    assert record.data.health_sha256 == runs.sha256_of(root / "protocol" / "health.toml")
    assert record.data.signal_version == runs.signal_version()
    assert record.environment.python == ".".join(map(str, sys.version_info[:3]))
    assert record.environment.cpu
    assert (record.environment.gpu, record.environment.precision) == (None, "float32")
    assert record.memory.rss_peak_mib > 10


@pytest.mark.parametrize(
    ("backend", "message"),
    [
        ("native", "NEUROPHM_BACKEND is 'native', and its module, neurophm_native, is not installed"),
        ("cuda", "NEUROPHM_BACKEND is 'cuda'; it can be auto, python or native"),
    ],
)
def test_an_engine_that_is_not_there_is_never_noted(
    folder: Path, monkeypatch: pytest.MonkeyPatch, backend: str, message: str
) -> None:
    monkeypatch.setenv("NEUROPHM_BACKEND", backend)
    monkeypatch.setitem(sys.modules, "neurophm_native", None)  # as if it was not installed, wherever this runs
    with pytest.raises(UserError, match=message):
        open_run(FILE, ORDER)
    assert not folder.exists()


@pytest.mark.parametrize(
    ("asked", "installed", "noted"),
    [
        ("auto", False, "python"),
        ("auto", True, "native"),
        ("python", True, "python"),
        ("native", True, "native"),
        (None, True, "python"),
    ],
)
def test_the_engine_that_is_noted_is_the_one_that_works(
    monkeypatch: pytest.MonkeyPatch, asked: str | None, installed: bool, noted: str
) -> None:
    module = ModuleType("neurophm_native")
    module.__spec__ = ModuleSpec("neurophm_native", None)
    monkeypatch.setitem(sys.modules, "neurophm_native", module if installed else None)
    monkeypatch.delenv("NEUROPHM_BACKEND", raising=False)
    if asked is not None:
        monkeypatch.setenv("NEUROPHM_BACKEND", asked)
    with open_run(FILE, ORDER) as run:
        assert run.record.environment.backend == noted


def test_an_installed_package_has_no_commit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    package = tmp_path / "site-packages" / "neurophm"
    package.mkdir(parents=True)
    (package / "a.py").write_text("one = 1\n")
    monkeypatch.setattr(runs, "_PACKAGE", package)
    with cut() as run:
        pass
    code = runs.read_run(run.directory).code
    assert (code.commit, code.dirty, code.lock_sha256) == (None, True, None)
    (package / "a.py").write_text("one = 2\n")
    with open_run(FILE, ORDER) as other:
        assert other.directory != run.directory  # what was measured with the old code is not mixed with the new


def test_no_file_mentions_the_personal_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "someone"))
    data = str(tmp_path / "someone" / "data")
    file = FILE.model_copy(update={"experiment": Choice(name="toy", params={"data": data, "other": "/home/data"})})
    with open_run(file, ("neurophm", "experiment", f"{tmp_path}/someone/toy.toml")) as run:
        pass
    assert "someone" not in (run.directory / "run.json").read_text()
    record = runs.read_run(run.directory)
    assert record.command[-1] == "~/toy.toml"
    assert record.config["experiment"] == {"name": "toy", "params": {"data": "~/data", "other": "/home/data"}}


def test_a_folder_that_is_not_a_run_is_listed_without_its_record(folder: Path) -> None:
    (folder / "20260101-000000-old").mkdir(parents=True)
    (folder / "20260101-000000-old" / "run.json").write_text('{"schema_version": 0}')
    (folder / "notes").mkdir()
    assert [(directory.name, record) for directory, record in all_runs()] == [("20260101-000000-old", None)]
    with open_run(FILE, ORDER) as run:
        assert run.directory.name != "20260101-000000-old"


def test_what_is_published_is_read_as_the_run_itself(tmp_path: Path) -> None:
    with open_run(FILE, ORDER) as run:
        run.log("line/seed-0", 1, {"loss": 2.0})
        run.measure("line/seed-0", rows(1.0))
    copy = runs.publish(run.directory, tmp_path / "results" / "topic")
    assert copy == tmp_path / "results" / "topic" / run.directory.name
    assert sorted(path.name for path in copy.iterdir()) == [
        "measures.csv",
        "metrics.jsonl",
        "run.json",
    ]  # not the units
    assert runs.read_run(copy) == run.record
    assert runs.read_measures(copy) == runs.read_measures(run.directory) == rows(1.0)
    with pytest.raises(UserError, match=f"{copy} is already there"):
        runs.publish(run.directory, tmp_path / "results" / "topic")


def test_a_large_file_is_published_compressed_and_always_the_same(tmp_path: Path) -> None:
    """A hook of this repository rejects files of more than one megabyte."""
    many = [Measure("toy", 0, "bench/a", f"toy/{bearing}", "mae_256", bearing / 7) for bearing in range(20_000)]
    with open_run(FILE, ORDER) as run:
        run.measure("line/seed-0", many)
    copies = [runs.publish(run.directory, tmp_path / name) for name in ("one", "two")]
    assert sorted(path.name for path in copies[0].iterdir()) == ["measures.csv.gz", "run.json"]  # nothing was trained
    packed = [(copy / "measures.csv.gz").read_bytes() for copy in copies]
    assert packed[0] == packed[1]
    assert gzip.decompress(packed[0]) == (run.directory / "measures.csv").read_bytes()
    assert runs.read_measures(copies[0]) == many


def test_two_runs_may_repeat_a_measure_and_not_contradict_it() -> None:
    directories: list[Path] = []
    for value in (2.5, 2.5 + 1e-12, 2.6):
        with open_run(FILE, ORDER) as run:
            run.measure("line/seed-0", rows(value))
        directories.append(run.directory)
    assert runs.read_measures(*directories[:2]) == rows(2.5)
    names = f"{directories[0].name} and {directories[2].name}"
    with pytest.raises(UserError, match=f"{names} disagree about the mae_256 of toy in toy/1, bench/a: 2.5 and 2.6"):
        runs.read_measures(*directories)


def test_a_file_of_measures_with_other_columns_is_explained(tmp_path: Path) -> None:
    (tmp_path / "measures.csv").write_text("method,value\nline,3\n")
    with pytest.raises(UserError, match=r"measures\.csv: its columns are method, value"):
        runs.read_measures(tmp_path)
