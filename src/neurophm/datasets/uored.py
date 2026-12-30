"""UORED-VAFCLS, of the University of Ottawa: twenty bearings, each one healthy and with two stages of its damage.

No other of these datasets has the same bearing before and after.
"""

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
from neurophm.datasets._trials import Matrix, inspected, shared, variables

_GEOMETRY = Geometry(elements=8, diameter=6.77, pitch=28.5)  # NSK 6203ZZ and FAFNIR 203KD measure the same
_BEARINGS = 20
_DAMAGE: tuple[tuple[str, str, Part], ...] = (  # five bearings with each one, in this order
    ("2_Inner_Race_Faults", "I", "inner_race"),
    ("3_Outer_Race_Faults", "O", "outer_race"),
    ("4_Ball_Faults", "B", "ball"),
    ("5_Cage_Faults", "C", "cage"),
)
_SAMPLES, _RATE_HZ = 420_000, 42_000.0
_COLUMNS = 5  # accelerometer, microphone, speed, load and temperature; the speed and the load are only in the first row
_GRAVITY = 9.80665  # metres per second squared, which is the unit of the accelerometer


class Params(Strict):
    """There is nothing to choose."""


class Uored:
    info = DatasetInfo(
        name="uored",
        title="University of Ottawa Rolling-element Dataset: Vibration and Acoustic Faults under Constant Load and "
        "Speed conditions (UORED-VAFCLS)",
        page="https://data.mendeley.com/datasets/y2px5tg92h/5",
        licence="CC BY 4.0",
        publishable=True,
        citation="M. Sehri, P. Dumond. University of Ottawa Rolling-element Dataset - Vibration and Acoustic Faults "
        "under Constant Load and Speed conditions (UORED-VAFCLS). Mendeley Data, V5, 2023. "
        "doi:10.17632/y2px5tg92h.5",
    )

    def geometry(self, bearing: str) -> Geometry | None:
        return _GEOMETRY

    def files(self) -> Sequence[RemoteFile]:
        return listed("_uored_files.json")

    def convert(self, raw: Path, sink: RecordSink) -> None:
        for number in range(1, _BEARINGS + 1):
            if pending(sink, str(number)):
                sink.trial(str(number), *_read(raw, number), scale=1 / _GRAVITY)


def _read(raw: Path, number: int) -> tuple[Single, list[RecordRow]]:
    folder, letter, part = _DAMAGE[(number - 1) // 5]
    names = (f"1_Healthy/H_{number}_0", f"{folder}/{letter}_{number}_1", f"{folder}/{letter}_{number}_2")
    matrix = Matrix(len(names), _SAMPLES, 1, np.float32)
    rows: list[RecordRow] = []
    for index, name in enumerate(names):
        original = (raw / f"{name}.mat").read_bytes()
        (table,) = variables(original, name.split("/")[1])
        if table.shape != (_SAMPLES, _COLUMNS):
            raise ValueError(f"{name} has a table of {table.shape} instead of {(_SAMPLES, _COLUMNS)}")
        matrix.put(name, index, table[:, :1].astype(np.float32), original)
        newtons = float(table[0, 3])
        row = shared(
            trial=str(number),
            bearing=f"uored/{number}",
            condition=f"1750 rpm, {newtons:g} N",
            channels=("accelerometer",),
            samples=_SAMPLES,
            rate_hz=_RATE_HZ,
            unit="g",
            speed_hz=1750 / 60,  # the nominal one: the one in the table gives some of the faults away
            load_n=newtons,
        )
        broken = (part,) if index else ()
        minute = index * _SAMPLES / _RATE_HZ / 60
        rows.append(replace(inspected(row, broken), index=index, row=index, minute=minute, sha256=matrix.sha256[index]))
    return matrix.samples, rows


def build(params: Params) -> DatasetSource:
    return Uored()
