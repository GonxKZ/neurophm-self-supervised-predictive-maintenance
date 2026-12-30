"""The pieces with which each dataset puts its trials together."""

import hashlib
from collections.abc import Collection, Sequence
from dataclasses import replace
from io import BytesIO

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy.io import loadmat

from neurophm.contracts.arrays import Double
from neurophm.contracts.datasets import RecordRow
from neurophm.contracts.faults import Part
from neurophm.contracts.signals import Unit


class Matrix[T: (np.int16, np.float32)]:
    """The records of a trial while they are read. They come in any order, and none may be missing or repeated."""

    samples: NDArray[T]  # [records, samples, columns]
    sha256: list[str]  # of the original of each record

    def __init__(self, records: int, samples: int, columns: int, dtype: type[T]) -> None:
        self.samples = np.zeros((records, samples, columns), dtype)
        self.sha256 = [""] * records

    def put(self, name: str, record: int, values: NDArray[T], original: bytes) -> None:
        """`name` is the one of the original, and `record` its position in time, from zero."""
        if not 0 <= record < len(self.sha256):
            raise ValueError(f"{name} would be record {record} of a trial with {len(self.sha256)}")
        if self.sha256[record]:
            raise ValueError(f"{name}: record {record} comes twice")
        if values.shape != self.samples.shape[1:]:
            raise ValueError(f"{name} has {values.shape} samples and columns instead of {self.samples.shape[1:]}")
        self.samples[record] = values
        self.sha256[record] = hashlib.sha256(original).hexdigest()

    def finish(self) -> None:
        missing = [record for record, digest in enumerate(self.sha256) if not digest]
        if missing:
            raise ValueError(f"{len(missing)} of {len(self.sha256)} records are missing, the first one is {missing[0]}")


def numbers(name: str, text: bytes, separator: str, columns: int, *, header: bool = False) -> Double:
    """[rows, columns] A text with a number in every cell. Any other thing is an error that names the file."""
    try:
        table = pl.read_csv(text, separator=separator, has_header=header, schema_overrides=[pl.Float64] * columns)
    except pl.exceptions.PolarsError as error:
        raise ValueError(f"{name}: {error}") from error
    values = table.to_numpy()
    if values.shape[1] != columns or not np.isfinite(values).all():
        raise ValueError(f"{name} does not have a number in each of its {columns} columns")
    return values


def variables(original: bytes, *names: str) -> list[Double]:
    """Some variables of a MATLAB file. SciPy only reads numbers from it and runs nothing."""
    found = loadmat(BytesIO(original), variable_names=names, spmatrix=False)
    return [found[name] for name in names]


def shared(
    *,
    trial: str,
    bearing: str,
    condition: str,
    channels: tuple[str, ...],
    samples: int,
    rate_hz: float,
    unit: Unit,
    columns: tuple[int, ...] | None = None,
    speed_hz: float | None = None,
    load_n: float | None = None,
) -> RecordRow:
    """What the records of a bearing have in common. The rest is not known until somebody says it."""
    return RecordRow(
        trial=trial,
        bearing=bearing,
        condition=condition,
        index=0,
        minute=0.0,
        row=0,
        samples=samples,
        columns=tuple(range(len(channels))) if columns is None else columns,
        channels=channels,
        rate_hz=rate_hz,
        unit=unit,
        speed_hz=speed_hz,
        load_n=load_n,
        valid=True,
        reason=None,
        damaged=None,
        outer_race=None,
        inner_race=None,
        ball=None,
        cage=None,
        remaining_minutes=None,
        failed=None,
        sha256="",
    )


def inspected(row: RecordRow, broken: Collection[Part]) -> RecordRow:
    """Somebody looked at the bearing and found those parts broken and no other. Without any, it is healthy."""
    return replace(
        row,
        damaged=bool(broken),
        outer_race="outer_race" in broken,
        inner_race="inner_race" in broken,
        ball="ball" in broken,
        cage="cage" in broken,
    )


def life(
    row: RecordRow,
    minutes: Double,
    sha256: Sequence[str],
    *,
    failed: bool,
    broken: Collection[Part] | None = None,
    stopped: Collection[int] = (),
    first: int = 0,
    beyond: float = 0.0,
) -> list[RecordRow]:
    """The records of a bearing that ran until its trial ended. `row` has what all of them share.

    What broke is only seen when the machine is taken apart. So the last valid record says it, and the ones before do
    not know. The records in `stopped` were saved with the machine still, and the life ends before them. `first` is the
    place of the life in the matrix, and `beyond`, the minutes that it went on after the last record.
    """
    last = max(record for record in range(len(sha256)) if record not in stopped)
    rows = [
        replace(
            row,
            index=record,
            row=first + record,
            minute=float(minute),
            valid=record not in stopped,
            reason="the machine was stopped" if record in stopped else None,
            remaining_minutes=float(minutes[last] - minute) + beyond if record <= last else None,
            failed=failed,
            sha256=digest,
        )
        for record, (minute, digest) in enumerate(zip(minutes, sha256, strict=True))
    ]
    if broken is not None:
        rows[last] = inspected(rows[last], broken)
    return rows
