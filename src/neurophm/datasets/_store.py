"""The converted files of a dataset, in the common format that `contracts/datasets.py` describes.

<data>/<dataset>/signals/<trial>.npy      the matrix of each trial
<data>/<dataset>/signals/<trial>.parquet  its rows and what it was made from, for a conversion that is cut to go on
<data>/<dataset>/records.parquet          one row per bearing and record
<data>/<dataset>/manifest.json            their fingerprints; it is written the last, and without it nothing is read
"""

import logging
import math
import re
from collections.abc import Iterable, Iterator, Sequence
from itertools import groupby, pairwise
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl
from numpy.typing import NDArray

from neurophm.components import create
from neurophm.config import Choice, Strict, UserError, data_folder, fingerprint, read_json
from neurophm.contracts.datasets import DatasetSource, RecordRow, RecordSink
from neurophm.contracts.runs import Sha256
from neurophm.contracts.signals import Geometry, Signal
from neurophm.files import replacing, sha256_of

type Matrix = NDArray[np.int16] | NDArray[np.float32]  # [records, samples, columns]

_log = logging.getLogger(__name__)

_MANIFEST = "manifest.json"
_RECORDS = "records.parquet"
_COLUMNS = {  # written down because a column where nothing is known has no type of its own
    "trial": pl.String,
    "bearing": pl.String,
    "condition": pl.String,
    "index": pl.Int64,
    "minute": pl.Float64,
    "row": pl.Int64,
    "samples": pl.Int64,
    "columns": pl.List(pl.Int64),
    "channels": pl.List(pl.String),
    "rate_hz": pl.Float64,
    "unit": pl.String,
    "speed_hz": pl.Float64,
    "load_n": pl.Float64,
    "valid": pl.Boolean,
    "reason": pl.String,
    "damaged": pl.Boolean,
    "outer_race": pl.Boolean,
    "inner_race": pl.Boolean,
    "ball": pl.Boolean,
    "cage": pl.Boolean,
    "remaining_minutes": pl.Float64,
    "failed": pl.Boolean,
    "sha256": pl.String,
}


class StoreManifest(Strict):
    schema_version: Literal[1] = 1
    dataset: str
    scales: dict[str, float]  # physical units per stored unit, by trial
    files: dict[str, Sha256]


class Store:
    """The converted files of one dataset."""

    dataset: str
    folder: Path
    table: pl.DataFrame  # one row per bearing and record, with the columns of `RecordRow`
    sha256: str  # of the converted files, from their manifest

    def __init__(self, dataset: str, folder: Path | None = None) -> None:
        """`folder` is `neurophm.config.data_folder()` unless a test gives another one."""
        self.dataset = dataset
        self.folder = (folder or data_folder()) / dataset
        if not (self.folder / _MANIFEST).exists():
            place = f"{self.folder} (NEUROPHM_DATA says where the data are)"
            raise UserError(f"there are no converted files of '{dataset}' in {place}; `neurophm convert` makes them")
        manifest = read_json(self.folder / _MANIFEST, StoreManifest)
        records = self._file(_RECORDS)
        if sha256_of(records) != manifest.files.get(_RECORDS):
            raise UserError(f"{records} has changed since it was converted")
        self.table = pl.read_parquet(records)
        self.sha256 = fingerprint(manifest)
        self._scales = manifest.scales
        self._matrices: dict[str, Matrix] = {}

    def bearings(self, names: Iterable[str]) -> list[str]:
        """The bearings behind the names of a split: "ims/1" is a whole trial with four of them."""
        members: dict[str, list[str]] = {}
        for trial, bearing in self.table.select("trial", "bearing").unique(maintain_order=True).iter_rows():
            members.setdefault(f"{self.dataset}/{trial}", []).append(bearing)
            members[bearing] = [bearing]
        found: dict[str, None] = {}  # a set that keeps the order
        for name in names:
            if name not in members:
                raise UserError(f"{self.dataset} has no bearing '{name}'")
            found.update(dict.fromkeys(members[name]))
        return list(found)

    def geometry(self, bearing: str) -> Geometry | None:
        module = Choice(name=self.dataset.replace("-", "_"))
        return create("datasets", module, DatasetSource).geometry(bearing)

    def signal(self, row: int) -> Signal:
        """The record of that row of the table, read through a memory map, scaled and without padding."""
        record = self.table.row(row, named=True)
        trial = record["trial"]
        if trial not in self._matrices:
            self._matrices[trial] = np.load(self._file(f"signals/{trial}.npy"), mmap_mode="r")
        stored = self._matrices[trial][record["row"]][: record["samples"]][:, record["columns"]]
        return Signal(
            samples=np.ascontiguousarray(stored.T * self._scales[trial], dtype=np.float32),
            rate_hz=record["rate_hz"],
            channels=tuple(record["channels"]),
            unit=record["unit"],
            speed_hz=record["speed_hz"],
            load_n=record["load_n"],
        )

    def _file(self, name: str) -> Path:
        path = self.folder / name
        if not path.is_file():
            raise UserError(f"{path} does not exist")
        return path


class StoreWriter:
    """Writes the common format: each trial at once and, at the end, what makes all of them readable.

    With `made_from`, the fingerprint of the originals and of the code that reads them, it also goes on with a
    conversion of the same that was cut: `has` finds the trials that were finished.
    """

    def __init__(self, dataset: str, folder: Path | None = None, made_from: str | None = None) -> None:
        self.dataset = dataset
        self.folder = (folder or data_folder()) / dataset
        self._made_from = made_from
        self._trials: dict[str, pl.DataFrame] = {}
        self._scales: dict[str, float] = {}
        self._files: dict[str, str] = {}

    def has(self, name: str) -> bool:
        """Whether the trial is there, made from the same and as it was left. If it is, it stays in the store."""
        matrix, card = self._paths(name)
        if self._made_from is None or not (matrix.is_file() and card.is_file()):
            return False
        notes = pl.read_parquet_metadata(card)
        if notes.get("made_from") != self._made_from or notes.get("matrix") != sha256_of(matrix):
            return False
        self._keep(name, pl.read_parquet(card), float(notes["scale"]), notes["matrix"])
        return True

    def trial(self, name: str, samples: Matrix, rows: Sequence[RecordRow], scale: float = 1.0) -> None:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise ValueError(f"invalid trial name: {name!r}")
        if name in self._trials:
            raise ValueError(f"trial {name} was already written")
        for problem in self._problems(name, samples, rows):
            raise ValueError(f"trial {name}: {problem}")
        matrix, card = self._paths(name)
        (self.folder / _MANIFEST).unlink(missing_ok=True)  # what there was is no longer a whole
        card.unlink(missing_ok=True)  # it belongs to the matrix that is about to be replaced
        with replacing(matrix) as output:
            np.save(output, samples)
        digest = sha256_of(matrix)
        table = pl.DataFrame({column: [getattr(row, column) for row in rows] for column in _COLUMNS}, schema=_COLUMNS)
        if self._made_from is not None:
            with replacing(card) as output:
                notes = {"made_from": self._made_from, "matrix": digest, "scale": repr(scale)}
                table.write_parquet(output, metadata=notes)
        self._keep(name, table, scale, digest)

    @property
    def table(self) -> pl.DataFrame:
        """The rows of the trials that it has until now, as the store will have them."""
        return pl.concat([pl.DataFrame(schema=_COLUMNS), *self._trials.values()], rechunk=True).sort("bearing", "index")

    def close(self) -> Store:
        (self.folder / _MANIFEST).unlink(missing_ok=True)
        with replacing(self.folder / _RECORDS) as output:
            self.table.write_parquet(output)
        files = {**self._files, _RECORDS: sha256_of(self.folder / _RECORDS)}
        manifest = StoreManifest(dataset=self.dataset, scales=self._scales, files=files)
        with replacing(self.folder / _MANIFEST) as output:
            output.write(manifest.model_dump_json(indent=2).encode())
        return Store(self.dataset, self.folder.parent)

    def _paths(self, name: str) -> tuple[Path, Path]:
        return self.folder / f"signals/{name}.npy", self.folder / f"signals/{name}.parquet"

    def _keep(self, name: str, table: pl.DataFrame, scale: float, digest: str) -> None:
        self._trials[name] = table
        self._scales[name] = scale
        self._files[f"signals/{name}.npy"] = digest

    def _problems(self, trial: str, samples: Matrix, rows: Sequence[RecordRow]) -> Iterator[str]:
        if samples.ndim != 3 or samples.dtype.name not in ("int16", "float32") or not rows:
            yield f"expected records in int16 or float32, got {len(rows)} for {samples.dtype} {samples.shape}"
            return
        taken = {bearing for others in self._trials.values() for bearing in others["bearing"].unique()}
        for bearing, group in groupby(sorted(rows, key=lambda r: (r.bearing, r.index)), key=lambda r: r.bearing):
            life = list(group)
            if not bearing.startswith(f"{self.dataset}/") or bearing in taken:
                yield f"{bearing} is not a bearing of {self.dataset}, or it is already in another trial"
            for row in life:
                if row.trial != trial:
                    yield f"{bearing} belongs to trial {row.trial}"
                yield from (f"{bearing}: {problem}" for problem in _misfits(row, samples.shape))
            for before, after in pairwise(life):
                if before.index == after.index:
                    yield f"{bearing}: record {after.index} is repeated"
                if not before.minute < after.minute:
                    yield f"{bearing}: the minutes do not grow: {before.minute} and then {after.minute}"


def _misfits(row: RecordRow, shape: tuple[int, ...]) -> Iterator[str]:
    """What cannot be true of a record in a matrix of that shape."""
    records, length, columns = shape
    if not math.isfinite(row.minute):
        yield f"record {row.index} has no minute"
    if not 0 <= row.row < records:
        yield f"row {row.row} is not in the matrix"
    if not 0 < row.samples <= length:
        yield f"{row.samples} samples in rows of {length}"
    if len(row.columns) != len(row.channels):
        yield f"{len(row.columns)} columns for {len(row.channels)} channels"
    if any(not 0 <= column < columns for column in row.columns):
        yield f"one of the columns {row.columns} is not in the matrix"


def pending(sink: RecordSink, trial: str) -> bool:
    """Whether the trial has to be converted. Only the writer of the store remembers an earlier conversion."""
    finished = isinstance(sink, StoreWriter) and sink.has(trial)
    _log.info("trial %s %s", trial, "was already converted" if finished else "is being converted")
    return not finished
