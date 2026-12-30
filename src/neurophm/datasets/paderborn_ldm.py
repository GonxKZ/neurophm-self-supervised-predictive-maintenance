"""Paderborn LDM: bearings that ran until they broke while their speed and their load changed all the time.

There are seventeen trials. These are the five that take the least to download.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import polars as pl

from neurophm.config import Strict
from neurophm.contracts.arrays import Single
from neurophm.contracts.datasets import DatasetInfo, DatasetSource, RecordRow, RecordSink, RemoteFile
from neurophm.contracts.faults import Part
from neurophm.contracts.health import HealthRule
from neurophm.contracts.signals import Geometry
from neurophm.datasets._archives import files_in
from neurophm.datasets._store import pending
from neurophm.datasets._trials import Matrix, life, shared, variables
from neurophm.health.clock import running_minutes

_GEOMETRY = Geometry(elements=19, diameter=3.18, pitch=35.5)  # 61806-2RS
_SENSORS = {"rear": "accHorizRear_A", "frontal": "accHorizFrontal_C"}  # and the variable that has each one
_SECONDS = 1.6
_G_PER_VOLT = 10.0


@dataclass(frozen=True, slots=True)
class _Trial:
    bytes: int
    sha256: str
    records: int
    rate_hz: float
    condition: str
    broken: tuple[Part, ...]  # what they found when they took it apart
    failed: bool = True


_TRIALS = {
    "B01": _Trial(
        965_866_495,
        "e4f0dd8648c5ef1d08472738df8c9d93565bee41f2fb8f27b8da7675313d780c",
        377,
        128_000.0,
        "2400 to 3000 rpm, 3300 to 3800 N",
        ("inner_race", "outer_race", "ball"),
    ),
    "B03": _Trial(
        1_463_649_321,
        "de5b4c157e17a7ebcd4db9bc33bc3b00bf5760773f6d9ade537abc895191199b",
        614,
        128_000.0,
        "2400 to 3000 rpm, 3300 to 3800 N",
        ("inner_race",),
    ),
    "B05": _Trial(
        1_243_922_707,
        "6edc3589eefc1469854d8c0b079d8f7980d758ab0bff54372dde6a6437dae148",
        572,
        128_000.0,
        "1500 to 3000 rpm, 2500 to 3800 N",
        ("ball",),
        failed=False,  # an error of the measuring system ended it, and no limit had been reached
    ),
    "B11": _Trial(
        2_601_830_594,
        "ed8c142d2f5f3ec5d094fa1d18c9353f718d43abba6cad38ce928793da62a81a",
        1953,
        64_000.0,
        "1500 to 2700 rpm, 3000 N",
        ("inner_race", "outer_race", "ball"),
    ),
    "B12": _Trial(
        1_123_760_656,
        "4926c6bd9330496e91aef995c1c3d86f3af8931cc2820a29463949a50d9ce640",
        767,
        64_000.0,
        "1500 to 2700 rpm, 3000 N",
        ("inner_race", "ball"),
    ),
}


class Params(Strict):
    """There is nothing to choose."""


class PaderbornLdm:
    info = DatasetInfo(
        name="paderborn-ldm",
        title="Run-to-failure data set of ball bearings subjected to time-varying load and speed conditions",
        page="https://zenodo.org/records/10868257",
        licence="CC BY 4.0",
        publishable=True,
        citation="O. K. Aimiyekagbon. Run-to-failure data set of ball bearings subjected to time-varying load and "
        "speed conditions. Zenodo, 2024. doi:10.5281/zenodo.10868257",
    )

    def geometry(self, bearing: str) -> Geometry | None:
        return _GEOMETRY

    def files(self) -> Sequence[RemoteFile]:
        return tuple(
            RemoteFile(
                name=f"{name}.zip",
                url=f"https://zenodo.org/api/records/10868257/files/{name}.zip/content",
                bytes=trial.bytes,
                sha256=trial.sha256,
            )
            for name, trial in _TRIALS.items()
        )

    def convert(self, raw: Path, sink: RecordSink) -> None:
        for name, trial in _TRIALS.items():
            if pending(sink, name):
                with ZipFile(raw / f"{name}.zip") as archive:
                    sink.trial(name, *_read(archive, name, trial), scale=_G_PER_VOLT)


def _read(archive: ZipFile, name: str, trial: _Trial) -> tuple[Single, list[RecordRow]]:
    table = pl.read_csv(archive.read(f"{name}/{name}_operatingConditions.csv"))
    samples = round(_SECONDS * trial.rate_hz)
    matrix = Matrix(trial.records, samples, len(_SENSORS), np.float32)
    for member in files_in(archive):
        if member.endswith(".mat"):
            original = archive.read(member)
            volts = np.hstack(variables(original, *_SENSORS.values())).astype(np.float32)
            number = int(member.removesuffix(".mat").rsplit("_M", 1)[1])  # with four digits in some trials, or five
            matrix.put(member, number - 1, volts, original)
    matrix.finish()
    moments = table["Time"].str.to_datetime("%d-%b-%Y %H:%M:%S")
    elapsed = (moments - moments[0]).dt.total_seconds().to_numpy() / 60
    row = shared(
        trial=name,
        bearing=f"paderborn-ldm/{name}",
        condition=trial.condition,
        channels=tuple(_SENSORS),
        samples=samples,
        rate_hz=trial.rate_hz,
        unit="g",
    )
    minutes = running_minutes(elapsed, HealthRule())
    rows = life(row, minutes, matrix.sha256, failed=trial.failed, broken=trial.broken)
    measured = zip(rows, table["meanAbs_speed / rpm"], table["meanAbs_statLoad / N"], strict=True)
    return matrix.samples, [replace(row, speed_hz=rpm / 60, load_n=newtons) for row, rpm, newtons in measured]


def build(params: Params) -> DatasetSource:
    return PaderbornLdm()
