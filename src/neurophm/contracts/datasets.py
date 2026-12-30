"""Public datasets: where their files are, what may be done with them and how they reach the common format.

Common format: `signals/<trial>.npy` holds [records, samples, columns] at the original rate and `records.parquet` has
one row per bearing and record with the fields of `RecordRow`. In IMS four bearings share the matrix of their trial.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray
from pydantic import Field

from neurophm.config import Strict
from neurophm.contracts.runs import Sha256
from neurophm.contracts.signals import Geometry, Unit


class RemoteFile(Strict):
    name: str
    url: str
    bytes: Annotated[int, Field(gt=0)]
    sha256: Sha256


class DatasetInfo(Strict):
    name: Annotated[str, Field(pattern=r"^[a-z0-9-]+$")]
    title: str
    page: str
    licence: str | None  # None when the source does not state one
    publishable: bool  # whether data and weights derived from it may be published
    citation: str


@dataclass(frozen=True, slots=True)
class RecordRow:
    """One bearing in one record. `None` always means "not known", never "no"."""

    trial: str  # unit of the split and name of the matrix: "3" in IMS, "1_1" in XJTU-SY
    bearing: str  # "ims/3-1", "xjtu-sy/1_1", "hust/6205-ball"
    condition: str
    index: int  # position of the record in the life of the bearing
    minute: float  # running time, without counting stops
    row: int  # position in the matrix
    samples: int  # real samples of this record; a shorter one is filled with zeros that nobody reads
    columns: tuple[int, ...]  # columns of the matrix that belong to this bearing
    channels: tuple[str, ...]
    rate_hz: float
    unit: Unit
    speed_hz: float | None
    load_n: float | None
    valid: bool
    reason: str | None  # why it is not valid
    damaged: bool | None
    outer_race: bool | None
    inner_race: bool | None
    ball: bool | None
    cage: bool | None
    remaining_minutes: float | None  # until the last valid record of the trial; None if the trial is not a life
    failed: bool | None  # False if the trial ended without a failure of this bearing
    sha256: str  # of the original file: it finds copies on two sides of a split


@runtime_checkable
class RecordSink(Protocol):
    """Writes the common format. A trial appears on disk only when it is complete."""

    def trial(
        self,
        name: str,
        samples: NDArray[np.int16] | NDArray[np.float32],  # [records, samples, columns]
        rows: Sequence[RecordRow],
        scale: float = 1.0,  # physical units per stored unit
    ) -> None: ...


@runtime_checkable
class DatasetSource(Protocol):
    """What each module of `neurophm.datasets` builds."""

    info: DatasetInfo

    def geometry(self, bearing: str) -> Geometry | None:
        """HUST has bearings of five models."""
        ...

    def files(self) -> Sequence[RemoteFile]: ...
    def convert(self, raw: Path, sink: RecordSink) -> None:
        """Reads the downloaded files without running anything from them."""
        ...
