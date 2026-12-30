"""C-MAPSS: simulated aircraft engines, flight after flight until they fail. They have no bearings and no vibration.

They are here to try the models of remaining life on a problem that many others have published. Each flight is a record
with a single sample of 24 values, and it counts as a minute.
"""

import hashlib
from collections.abc import Sequence
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from neurophm.config import Strict
from neurophm.contracts.arrays import Double
from neurophm.contracts.datasets import DatasetInfo, DatasetSource, RecordRow, RecordSink, RemoteFile
from neurophm.contracts.signals import Geometry
from neurophm.datasets._store import pending
from neurophm.datasets._trials import life, shared

_FILE = RemoteFile(
    name="CMAPSSData.zip",
    url="https://data.nasa.gov/docs/legacy/CMAPSSData.zip",
    bytes=12_425_978,
    sha256="74bef434a34db25c7bf72e668ea4cd52afe5f2cf8e44367c55a82bfd91a5a34f",
)
_CHANNELS = (*(f"setting_{number}" for number in range(1, 4)), *(f"sensor_{number}" for number in range(1, 22)))
_ENGINES = {"FD001": (100, 100), "FD002": (260, 259), "FD003": (100, 100), "FD004": (249, 248)}  # train and test


class Params(Strict):
    """There is nothing to choose."""


class Cmapss:
    info = DatasetInfo(
        name="cmapss",
        title="CMAPSS Jet Engine Simulated Data",
        page="https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data",
        licence=None,
        publishable=False,
        citation="A. Saxena, K. Goebel, D. Simon, N. Eklund. Damage Propagation Modeling for Aircraft Engine "
        "Run-to-Failure Simulation. 1st International Conference on Prognostics and Health Management (PHM08), "
        "Denver, CO, 2008.",
    )

    def geometry(self, bearing: str) -> Geometry | None:
        return None

    def files(self) -> Sequence[RemoteFile]:
        return (_FILE,)

    def convert(self, raw: Path, sink: RecordSink) -> None:
        with ZipFile(raw / _FILE.name) as archive:
            for subset, (train, test) in _ENGINES.items():
                if pending(sink, f"{subset}-train"):
                    text = archive.read(f"train_{subset}.txt")
                    _convert(f"{subset}-train", text, np.zeros(train), sink)
                if pending(sink, f"{subset}-test"):
                    left = np.loadtxt(archive.read(f"RUL_{subset}.txt").splitlines())
                    if len(left) != test:
                        raise ValueError(f"RUL_{subset}.txt has {len(left)} engines instead of {test}")
                    _convert(f"{subset}-test", archive.read(f"test_{subset}.txt"), left, sink)


def _convert(trial: str, text: bytes, left: Double, sink: RecordSink) -> None:
    """`left` has the flights that each engine could still make after the last one in the file."""
    lines = text.splitlines()
    table = np.loadtxt(lines)
    if table.shape[1] != 2 + len(_CHANNELS):
        raise ValueError(f"{trial} has {table.shape[1]} columns instead of {2 + len(_CHANNELS)}")
    # An engine and a flight say nothing about what was measured, so a copy with another number is still a copy
    sha256 = [hashlib.sha256(line.split(maxsplit=2)[2].strip()).hexdigest() for line in lines]
    rows: list[RecordRow] = []
    for number, beyond in enumerate(left.tolist(), 1):
        places = np.flatnonzero(table[:, 0] == number)
        first, flights = int(places[0]), len(places)
        if not np.array_equal(table[first : first + flights, 1], np.arange(1, flights + 1)):
            raise ValueError(f"{trial}: the flights of engine {number} are not in order")
        row = shared(
            trial=trial,
            bearing=f"cmapss/{trial}-{number}",
            condition=trial.partition("-")[0],
            channels=_CHANNELS,
            samples=1,
            rate_hz=1 / 60,
            unit="unknown",
        )
        own = sha256[first : first + flights]
        rows += life(row, np.arange(float(flights)), own, failed=True, first=first, beyond=beyond)
    if len(rows) != len(table):
        raise ValueError(f"{trial} has flights of more than {len(left)} engines")
    sink.trial(trial, table[:, None, 2:].astype(np.float32), rows)


def build(params: Params) -> DatasetSource:
    return Cmapss()
