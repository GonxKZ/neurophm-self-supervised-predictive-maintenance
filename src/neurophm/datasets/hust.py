"""HUST, of the Hanoi University of Science and Technology: bearings of five models with each kind of damage.

Nothing wears out here. Each bearing is healthy or already has its damage, and it is recorded with three loads.
"""

import hashlib
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np

from neurophm.config import Strict
from neurophm.contracts.arrays import Single
from neurophm.contracts.datasets import DatasetInfo, DatasetSource, RecordRow, RecordSink, RemoteFile
from neurophm.contracts.faults import Part
from neurophm.contracts.signals import Geometry
from neurophm.datasets._download import listed
from neurophm.datasets._store import pending
from neurophm.datasets._trials import inspected, shared, variables

_GEOMETRY = {
    "6204": Geometry(elements=8, diameter=7.6, pitch=33.5),
    "6205": Geometry(elements=9, diameter=7.8, pitch=38.5),
    "6206": Geometry(elements=9, diameter=9.0, pitch=46.0),
    "6207": Geometry(elements=9, diameter=11.0, pitch=53.5),
    "6208": Geometry(elements=9, diameter=12.0, pitch=60.0),
}
_DAMAGE: dict[str, tuple[str, tuple[Part, ...]]] = {  # how the files name it
    "healthy": ("N", ()),
    "inner": ("I", ("inner_race",)),
    "outer": ("O", ("outer_race",)),
    "ball": ("B", ("ball",)),
    "inner-ball": ("IB", ("inner_race", "ball")),
    "inner-outer": ("IO", ("inner_race", "outer_race")),
    "outer-ball": ("OB", ("outer_race", "ball")),
}
_ABSENT = {"6204-ball", "6204-inner-ball"}
_WATTS = (0, 200, 400)  # what the shaft drives
_RATE_HZ = 51_200.0


class Params(Strict):
    """There is nothing to choose."""


class Hust:
    info = DatasetInfo(
        name="hust",
        title="HUST bearing: a practical dataset for ball bearing fault diagnosis",
        page="https://data.mendeley.com/datasets/cbv7jyx4p9/3",
        licence="CC BY 4.0",
        publishable=True,
        citation="N. D. Thuan, H. S. Hong. HUST bearing: a practical dataset for ball bearing fault diagnosis. "
        "Mendeley Data, V3, 2023. doi:10.17632/cbv7jyx4p9.3",
    )

    def geometry(self, bearing: str) -> Geometry | None:
        return _GEOMETRY[bearing.removeprefix("hust/").split("-")[0]]

    def files(self) -> Sequence[RemoteFile]:
        return listed("_hust_files.json")

    def convert(self, raw: Path, sink: RecordSink) -> None:
        for model in _GEOMETRY:
            for damage in _DAMAGE:
                trial = f"{model}-{damage}"
                if trial not in _ABSENT and pending(sink, trial):
                    sink.trial(trial, *_read(raw, model, damage))


def _read(raw: Path, model: str, damage: str) -> tuple[Single, list[RecordRow]]:
    letters, broken = _DAMAGE[damage]
    originals = [(raw / f"{letters}{model[-1]}0{watts // 100}.mat").read_bytes() for watts in _WATTS]
    # `fs` sounds like a sampling rate, and it is the speed of the shaft
    recordings = [variables(original, "data", "fs") for original in originals]
    matrix = np.zeros((len(_WATTS), max(len(data) for data, _ in recordings), 1), np.float32)
    rows: list[RecordRow] = []
    minute = 0.0
    for index, (data, speed) in enumerate(recordings):  # most of them last ten seconds, and the others from 2 to 11
        matrix[index, : len(data)] = data
        row = shared(
            trial=f"{model}-{damage}",
            bearing=f"hust/{model}-{damage}",
            condition=f"{_WATTS[index]} W",
            channels=("accelerometer",),
            samples=len(data),
            rate_hz=_RATE_HZ,
            unit="unknown",
            speed_hz=float(speed.item()),
        )
        sha256 = hashlib.sha256(originals[index]).hexdigest()
        rows.append(replace(inspected(row, broken), index=index, row=index, minute=minute, sha256=sha256))
        minute += len(data) / _RATE_HZ / 60
    return matrix, rows


def build(params: Params) -> DatasetSource:
    return Hust()
