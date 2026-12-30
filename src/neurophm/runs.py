"""Each run is a folder of text files, and running the same order again goes on where it was cut.

<runs>/<id>/run.json       the `RunRecord`: what was run, with what and on what
<runs>/<id>/units/         one file of measures for each finished unit of work
<runs>/<id>/measures.csv   all of them together, always in the same order
<runs>/<id>/metrics.jsonl  one line per unit and step

The process that works on a run holds a lock on its folder. The system releases it when the process dies, and that is
how a run that says "running" is known to be dead.

results/<topic>/<id>/ has a copy of what backs a table: all of it but the units, and compressed if it is large.
"""

import csv
import fcntl
import gzip
import io
import json
import math
import os
import platform
import re
import resource
import shutil
import subprocess  # nosec B404 # only runs git, with fixed arguments
import sys
import time
from collections.abc import Iterable, Mapping, Sequence
from contextlib import suppress
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
from pathlib import Path
from types import TracebackType
from typing import Literal, NamedTuple, Self, cast

from pydantic import JsonValue

from neurophm.config import UserError, explaining, fingerprint, read_json, runs_folder
from neurophm.contracts.runs import Code, Data, Environment, ExperimentFile, Measure, Memory, RunRecord, Timing
from neurophm.files import replacing, sha256_of
from neurophm.signal.definition import signal_version

_PACKAGE = Path(__file__).parent
_PROTOCOL = Path("protocol")  # in the current folder, as the data and the runs
_RECORD, _UNITS, _MEASURES, _METRICS = "run.json", "units", "measures.csv", "metrics.jsonl"
_UNIT = re.compile(r"[a-z0-9][a-z0-9_.=-]*(/[a-z0-9][a-z0-9_.=-]*)*")
_LARGE = 500_000  # bytes: Git keeps every file for ever, and one of these shrinks to a tenth


class Run:
    """The `Recorder` of the run that this process has open. Leaving its block closes it."""

    def __init__(self, directory: Path, record: RunRecord, lock: int, minutes: float | None) -> None:
        self.directory = directory
        self.seeds = record.seeds
        self.record = record
        self._lock = lock
        self._begin = time.monotonic()
        self._turn = math.inf if minutes is None else 60 * minutes
        self._stopped = False
        _save(directory, record)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None
    ) -> None:
        if isinstance(error, Exception):
            self._close("failed")
        else:
            self._close("done" if error is None and not self._stopped else "interrupted")

    def uses(self, name: str, sha256: str) -> None:
        inputs = self.record.data.inputs
        if inputs.get(name, sha256) != sha256:
            raise UserError(f"{name} has changed since this run started; delete {self.directory} to begin again")
        self._update(data=self.record.data.model_copy(update={"inputs": {**inputs, name: sha256}}))

    def finished(self, unit: str) -> bool:
        return self._file(unit).is_file()

    def measure(self, unit: str, rows: Iterable[Measure]) -> None:
        if self.finished(unit):
            raise ValueError(f"{unit} was already finished")
        with replacing(self._file(unit)) as file:
            file.write(_csv(row._replace(value=float(row.value)) for row in rows))

    def log(self, unit: str, step: int, values: Mapping[str, float]) -> None:
        known = {name: value if math.isfinite(value) else None for name, value in values.items()}
        with (self.directory / _METRICS).open("a", encoding="utf-8") as file:
            file.write(json.dumps({"unit": unit, "step": step, **known}) + "\n")

    def artifact(self, path: Path) -> None:
        if not path.resolve().is_relative_to(self.directory.resolve()):
            raise ValueError(f"{path} is not in the folder of the run")
        name = path.resolve().relative_to(self.directory.resolve()).as_posix()
        self._update(artifacts={**self.record.artifacts, name: sha256_of(path)})

    def time_is_up(self) -> bool:
        self._stopped = self._stopped or time.monotonic() - self._begin >= self._turn
        return self._stopped

    def _file(self, unit: str) -> Path:
        if not _UNIT.fullmatch(unit):
            raise ValueError(f"invalid unit name: '{unit}'")
        return self.directory / _UNITS / f"{unit}.csv"

    def _update(self, **changes: object) -> None:
        self.record = self.record.model_copy(update=changes)
        _save(self.directory, self.record)

    def _close(self, status: Literal["interrupted", "done", "failed"]) -> None:
        try:
            units = sorted((self.directory / _UNITS).rglob("*.csv"))
            with replacing(self.directory / _MEASURES) as file:
                file.write(b"".join([_csv([Measure._fields]), *(unit.read_bytes() for unit in units)]))
            _tidy(self.directory / _METRICS)
            spent, gpu, before = time.monotonic() - self._begin, _gpu(), self.record
            timing = before.time.model_copy(
                update={
                    "finished_at": None if status == "interrupted" else datetime.now(UTC),
                    "wall_s": before.time.wall_s + spent,
                    "gpu_s": before.time.gpu_s + (spent if gpu else 0),
                }
            )
            memory = Memory(
                rss_peak_mib=max(before.memory.rss_peak_mib, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
                gpu_peak_mib=max(before.memory.gpu_peak_mib, gpu.peak_mib if gpu else 0),
            )
            used = {"gpu": gpu.name, "cuda": gpu.cuda, "precision": "bfloat16"} if gpu else {}
            environment = before.environment.model_copy(update=used)
            self._update(status=status, time=timing, memory=memory, environment=environment)
        finally:
            os.close(self._lock)


def open_run(file: ExperimentFile, command: Sequence[str]) -> Run:
    """Goes on with the last run of this configuration and this code that did not reach its end, or starts another."""
    new = _describe(file, command)
    for directory, record in reversed(_records()):
        if record is None or _conditions(record) != _conditions(new):
            continue
        lock = _take(directory, patience=0.5)  # `all_runs` holds it for a moment
        if lock is None:
            continue
        latest = read_run(directory)
        if latest.status == "done":
            os.close(lock)
            continue
        _tidy(directory / _METRICS)
        code = latest.code.model_copy(update={"dirty": latest.code.dirty or new.code.dirty})
        timing = latest.time.model_copy(update={"resumed": latest.time.resumed + 1, "finished_at": None})
        going_on = latest.model_copy(update={"status": "running", "code": code, "time": timing})
        return Run(directory, going_on, lock, file.minutes)
    return _start(new, file.minutes)


def all_runs() -> list[tuple[Path, RunRecord | None]]:
    """Every run, the oldest first. The ones whose process died are marked as interrupted.

    None is a run.json that cannot be read, such as one of another version.
    """
    found = _records()
    for at, (directory, record) in enumerate(found):
        if record is None or record.status != "running":
            continue
        lock = _take(directory)
        if lock is None:  # somebody is working on it
            continue
        latest = read_run(directory)  # again, because it may have reached its end in the meantime
        if latest.status == "running":
            latest = latest.model_copy(update={"status": "interrupted"})
            _save(directory, latest)
        os.close(lock)
        found[at] = directory, latest
    return found


def read_run(directory: Path) -> RunRecord:
    return read_json(directory / _RECORD, RunRecord)


def read_measures(*directories: Path) -> list[Measure]:
    """What several runs measured, all together. Something that was measured twice has to have given the same."""
    found: dict[Measure, tuple[float, Path]] = {}
    for directory in directories:
        for measure in _lines(directory):
            line = measure._replace(value=0.0)
            value, where = found.setdefault(line, (measure.value, directory))
            if not math.isclose(value, measure.value, rel_tol=1e-9, abs_tol=1e-12):
                raise UserError(
                    f"{where.name} and {directory.name} disagree about the {line.metric} of {line.method} in "
                    f"{line.bearing}, {line.split}: {value:g} and {measure.value:g}"
                )
    return [line._replace(value=value) for line, (value, _) in found.items()]


def publish(directory: Path, folder: Path) -> Path:
    """Copies what backs a table to its own folder in `folder`: neither weights nor predictions."""
    copy = folder / directory.name
    if copy.exists():
        raise UserError(f"{copy} is already there")
    for name in (_METRICS, _MEASURES, _RECORD):  # the record goes last: without it, the folder is not a run
        if name == _METRICS and not (directory / name).is_file():
            continue  # it trained nothing
        with explaining(directory / name):
            content = (directory / name).read_bytes()
        large = len(content) > _LARGE
        with replacing(copy / (f"{name}.gz" if large else name)) as file:
            file.write(gzip.compress(content, mtime=0) if large else content)
    return copy


def _lines(directory: Path) -> list[Measure]:
    path = directory / _MEASURES
    packed = directory / f"{_MEASURES}.gz"
    with explaining(path):
        content = gzip.decompress(packed.read_bytes()) if packed.is_file() else path.read_bytes()
        columns, *rows = csv.reader(io.StringIO(content.decode()))
        if tuple(columns) != Measure._fields:
            raise UserError(f"its columns are {', '.join(columns)}")
        return [
            Measure(method, int(seed), split, bearing, metric, float(value), int(labels), int(draw), setting)
            for method, seed, split, bearing, metric, value, labels, draw, setting in rows
        ]


def _start(new: RunRecord, minutes: float | None) -> Run:
    folder, name, attempt = runs_folder(), new.id, 1
    with explaining(f"the folder of the runs, {folder}"):
        folder.mkdir(parents=True, exist_ok=True)
        while True:
            directory = folder / name
            with suppress(FileExistsError):
                directory.mkdir()
                lock = _take(directory)
                if lock is not None:
                    return Run(directory, new.model_copy(update={"id": name}), lock, minutes)
            attempt += 1  # another run started in the same second
            name = f"{new.id}-{attempt}"


def _describe(file: ExperimentFile, command: Sequence[str]) -> RunRecord:
    config = cast("dict[str, JsonValue]", json.loads(_anonymous(file.model_dump_json(exclude={"minutes"}))))
    now = datetime.now(UTC)
    return RunRecord(
        id=f"{now:%Y%m%d-%H%M%S}-{file.experiment.name.replace('_', '-')}",
        status="running",
        command=tuple(map(_anonymous, command)),
        code=_code(),
        config=config,
        config_sha256=fingerprint(config),
        seeds=file.seeds,
        data=Data(
            splits_sha256=_known(_PROTOCOL / "splits.toml"),
            health_sha256=_known(_PROTOCOL / "health.toml"),
            protocol_sha256=_known(_PROTOCOL / "PROTOCOL.md"),
            signal_version=signal_version(),
        ),
        environment=_environment(),
        time=Timing(started_at=now),
    )


def _conditions(record: RunRecord) -> tuple[object, ...]:
    """What has to be the same for a run to go on: anything else would mix two experiments in one table.

    What is left out is noted on the way: the inputs, which `Run.uses` compares, the GPU and the unsaved changes.
    """
    code = record.code.model_copy(update={"dirty": False})
    data = record.data.model_copy(update={"inputs": {}})
    environment = record.environment.model_copy(update={"gpu": None, "cuda": None, "precision": "float32"})
    return record.config_sha256, code, data, environment


def _records() -> list[tuple[Path, RunRecord | None]]:
    found: list[tuple[Path, RunRecord | None]] = []
    for path in sorted(runs_folder().glob(f"*/{_RECORD}")):
        try:
            found.append((path.parent, read_run(path.parent)))
        except UserError:
            found.append((path.parent, None))
    return found


def _save(directory: Path, record: RunRecord) -> None:
    with replacing(directory / _RECORD) as file:
        file.write(record.model_dump_json(indent=2).encode())


def _take(directory: Path, patience: float = 0.0) -> int | None:
    """The lock of a run, or None if another process still has it after `patience` seconds."""
    handle = os.open(directory, os.O_RDONLY)
    end = time.monotonic() + patience
    while True:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if time.monotonic() >= end:
                os.close(handle)
                return None
            time.sleep(0.05)
        else:
            return handle


def _csv(rows: Iterable[Sequence[object]]) -> bytes:
    text = io.StringIO()
    csv.writer(text, lineterminator="\n").writerows(rows)
    return text.getvalue().encode()


def _tidy(path: Path) -> None:
    """One line per unit and step, the last one written, and without the one that a cut left half way."""
    if not path.is_file():
        return
    lines: dict[tuple[str, int], str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        with suppress(json.JSONDecodeError):
            entry = json.loads(line)
            lines[entry["unit"], entry["step"]] = line
    with replacing(path) as file:
        file.write("".join(f"{line}\n" for line in lines.values()).encode())


def _known(path: Path) -> str | None:
    return sha256_of(path) if path.is_file() else None


def _anonymous(text: str) -> str:
    """Without the path of the personal folder, which says who ran it and changes from one machine to another."""
    home = Path.home()
    if home == home.parent:  # the root folder, in some containers
        return text
    return re.sub(rf'{re.escape(str(home))}(?=[/"\s]|$)', "~", text)


def _code() -> Code:
    """The commit, if the package runs from its repository and not from an installed copy, and its own files."""
    source = _fingerprint_of_the_code()
    if _git("ls-files", "--error-unmatch", "__init__.py") is None:
        return Code(commit=None, dirty=True, lock_sha256=None, source_sha256=source)
    lock = Path(_git("rev-parse", "--show-toplevel") or "") / "uv.lock"
    return Code(
        commit=_git("rev-parse", "HEAD"),
        dirty=_git("status", "--porcelain") != "",
        lock_sha256=_known(lock),
        source_sha256=source,
    )


def _git(*order: str) -> str | None:
    """What git answers in the folder of the package, or None if it fails or is not installed."""
    program = shutil.which("git")
    if program is None:
        return None
    done = subprocess.run(  # noqa: S603 - fixed arguments  # nosec B603
        [program, "-C", str(_PACKAGE), *order], capture_output=True, text=True, check=False
    )
    return done.stdout.strip() if done.returncode == 0 else None


def _fingerprint_of_the_code() -> str:
    files = {path.relative_to(_PACKAGE).as_posix(): sha256_of(path) for path in _PACKAGE.rglob("*.py")}
    return fingerprint(dict(sorted(files.items())))


def _environment() -> Environment:
    """What is known before the run touches the GPU; the rest is noted when it closes."""
    try:
        torch = version("torch")
    except PackageNotFoundError:
        torch = None
    python = platform.python_version()
    return Environment(
        python=python, cpu=_processor(), gpu=None, torch=torch, cuda=None, precision="float32", backend=_backend()
    )


def _backend() -> Literal["python", "native"]:
    """The engine that the heavy computations will really use, whatever was asked for."""
    asked = os.environ.get("NEUROPHM_BACKEND", "python")
    if asked not in ("auto", "python", "native"):
        raise UserError(f"NEUROPHM_BACKEND is '{asked}'; it can be auto, python or native")
    installed = find_spec("neurophm_native") is not None
    if asked == "native" and not installed:
        raise UserError("NEUROPHM_BACKEND is 'native', and its module, neurophm_native, is not installed")
    return "native" if installed and asked != "python" else "python"


def _processor() -> str:
    with suppress(OSError):
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", maxsplit=1)[1].strip()
    return platform.processor() or platform.machine()


class _Gpu(NamedTuple):
    name: str
    cuda: str | None
    peak_mib: float


def _gpu() -> _Gpu | None:
    """The GPU, if this process has used it. PyTorch is not loaded only to ask: the service does not have it."""
    if "torch" not in sys.modules:
        return None
    import torch  # noqa: PLC0415 - already loaded

    if not torch.cuda.is_initialized():
        return None
    return _Gpu(torch.cuda.get_device_name(), torch.version.cuda, torch.cuda.max_memory_reserved() / 2**20)
