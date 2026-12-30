"""Bearings of the IMS center: three trials with four of them on the same shaft, which ran until some broke.

Each record is about a second of signal as text, in a file whose name is the moment when it was saved. The archive of
the third trial does not store them in that order.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np

from neurophm.config import Strict
from neurophm.contracts.arrays import Double
from neurophm.contracts.datasets import DatasetInfo, DatasetSource, RecordRow, RecordSink, RemoteFile
from neurophm.contracts.faults import Part
from neurophm.contracts.health import HealthRule
from neurophm.contracts.signals import Geometry
from neurophm.datasets._archives import SevenZip
from neurophm.datasets._store import pending
from neurophm.datasets._trials import Matrix, life, numbers, shared
from neurophm.health.clock import running_minutes

_FILE = RemoteFile(
    name="IMS.zip",
    url="https://data.nasa.gov/docs/legacy/IMS.zip",
    bytes=1_061_902_801,
    sha256="6cb42c263b0281c725abf99f4b9fcf49915c949f31dbd2333877dc2e06ce9ec2",
)
_GEOMETRY = Geometry(elements=16, diameter=0.331, pitch=2.815, contact_deg=15.17)  # Rexnord ZA-2115, in inches
_SAMPLES = 20_480
_RATE_HZ = 20_480.0  # its document says 20 kHz, but also that each record lasts one second
_STEP = 5 / 2048  # volts; the converter has 12 bits for ±5 V, and the text rounds each step to the millivolt
_STILL = 0.02  # volts of RMS: there is 0.001 with the machine stopped, and never less than 0.04 while it turns


@dataclass(frozen=True, slots=True)
class _Trial:
    archive: str
    records: int
    sensors: tuple[str, ...]  # on each bearing
    broken: Mapping[int, Part] = field(default_factory=dict[int, Part])


_TRIALS = {
    "1": _Trial("IMS/1st_test.rar", 2156, ("x", "y"), {3: "inner_race", 4: "ball"}),
    "2": _Trial("IMS/2nd_test.rar", 984, ("accelerometer",), {1: "outer_race"}),
    "3": _Trial("IMS/3rd_test.rar", 6324, ("accelerometer",), {3: "outer_race"}),
}


class Params(Strict):
    """There is nothing to choose."""


class Ims:
    info = DatasetInfo(
        name="ims",
        title="IMS Bearings, Center for Intelligent Maintenance Systems, University of Cincinnati",
        page="https://data.nasa.gov/dataset/ims-bearings",
        licence=None,
        publishable=False,
        citation="J. Lee, H. Qiu, G. Yu, J. Lin, and Rexnord Technical Services (2007). IMS, University of Cincinnati. "
        "Bearing Data Set, NASA Prognostics Data Repository, NASA Ames Research Center.",
    )

    def geometry(self, bearing: str) -> Geometry | None:
        return _GEOMETRY

    def files(self) -> Sequence[RemoteFile]:
        return (_FILE,)

    def convert(self, raw: Path, sink: RecordSink) -> None:
        with ZipFile(raw / _FILE.name) as whole:
            for name, trial in _TRIALS.items():
                if pending(sink, name):
                    with whole.open(trial.archive) as inner, SevenZip.held(inner) as archive:
                        matrix, minutes = _read(archive, trial)
                    sink.trial(name, matrix.samples, _rows(name, trial, matrix, minutes), scale=_STEP)


def _read(archive: SevenZip, trial: _Trial) -> tuple[Matrix[np.int16], Double]:
    names = sorted(member.name for member in archive.members)  # each one is a moment, from the year to the second
    places = {name: place for place, name in enumerate(names)}
    columns = 4 * len(trial.sensors)
    matrix = Matrix(trial.records, _SAMPLES, columns, np.int16)
    for name, text in archive.read():
        steps = np.rint(numbers(name, text, "\t", columns) / _STEP)
        matrix.put(name, places[name], steps.astype(np.int16), text)
    matrix.finish()
    moments = [datetime.strptime(PurePosixPath(name).name, "%Y.%m.%d.%H.%M.%S") for name in names]
    elapsed = np.array([(moment - moments[0]).total_seconds() / 60 for moment in moments])
    return matrix, running_minutes(elapsed, HealthRule())


def _rows(name: str, trial: _Trial, matrix: Matrix[np.int16], minutes: Double) -> list[RecordRow]:
    still = {at for at, record in enumerate(matrix.samples) if record.std(axis=0).max() * _STEP < _STILL}
    rows: list[RecordRow] = []
    for number in range(1, 5):
        first = (number - 1) * len(trial.sensors)
        row = shared(
            trial=name,
            bearing=f"ims/{name}-{number}",
            condition="2000 rpm, 6000 lb",
            channels=trial.sensors,
            columns=tuple(range(first, first + len(trial.sensors))),
            samples=_SAMPLES,
            rate_hz=_RATE_HZ,
            unit="V",
            speed_hz=2000 / 60,
            load_n=26_689.0,
        )
        part = trial.broken.get(number)
        broken = None if part is None else (part,)
        rows += life(row, minutes, matrix.sha256, failed=part is not None, broken=broken, stopped=still)
    return rows


def build(params: Params) -> DatasetSource:
    return Ims()
