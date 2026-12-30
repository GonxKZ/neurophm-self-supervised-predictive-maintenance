"""PRONOSTIA, of the FEMTO-ST institute: seventeen bearings that an excessive load wears out in hours.

It was the challenge of the PHM conference of 2012. A tenth of a second is recorded every ten. The clock of some files
is wrong, so the time comes from their number.
"""

import re
from collections import defaultdict
from collections.abc import Sequence
from io import BytesIO
from pathlib import Path
from typing import Literal
from zipfile import ZipFile

import numpy as np

from neurophm.config import Strict
from neurophm.contracts.datasets import DatasetInfo, DatasetSource, RecordSink, RemoteFile
from neurophm.contracts.signals import Geometry
from neurophm.datasets._archives import files_in
from neurophm.datasets._store import pending
from neurophm.datasets._trials import Matrix, life, numbers, shared

_FILES = {
    "nasa": RemoteFile(
        name="10._FEMTO_Bearing.zip",
        url="https://web.archive.org/web/20250311205237id_/https://phm-datasets.s3.amazonaws.com/NASA/10.+FEMTO+Bearing.zip",
        bytes=1_157_035_288,
        sha256="e21bb22bd8d54fd18ebe98b4b4e094c0c40469bda19811a2a642d5cc84ebd81f",
    ),
    "github": RemoteFile(
        name="ieee-phm-2012-data-challenge-dataset.zip",
        url="https://codeload.github.com/Lucky-Loek/ieee-phm-2012-data-challenge-dataset/zip/129d43e0aa71e1da992bb4c0f69d54fd990c58cf",
        bytes=766_391_164,
        sha256="1179a473908088d76cd6bf10ab8460c431aeffef142ee068382a8461d56c286f",
    ),
}
_INNER = "10. FEMTO Bearing/FEMTOBearingDataSet.zip"  # in the copy of NASA, which has archives inside archives
_SETS = ("Training_set.zip", "Validation_Set.zip")  # the other one repeats the beginning of the lives of the second
_NAME = re.compile(r"(?:.*/)?(?:Learning_set|Full_Test_Set)/Bearing(\d_\d)/acc_(\d{5})\.csv")
_GEOMETRY = Geometry(elements=13, diameter=3.5, pitch=25.6)
_CONDITIONS = {"1": (1800, 4000), "2": (1650, 4200), "3": (1500, 5000)}  # rpm and newtons
_SAMPLES, _RATE_HZ, _MINUTES = 2560, 25_600.0, 10 / 60
_RECORDS = {
    "1_1": 2803, "1_2": 871, "1_3": 2375, "1_4": 1428, "1_5": 2463, "1_6": 2448, "1_7": 2259,
    "2_1": 911, "2_2": 797, "2_3": 1955, "2_4": 751, "2_5": 2311, "2_6": 701, "2_7": 230,
    "3_1": 515, "3_2": 1637, "3_3": 434,
}  # fmt: skip


class Params(Strict):
    source: Literal["nasa", "github"] = "nasa"  # the second one is the same on a much faster server


class Femto:
    info = DatasetInfo(
        name="femto",
        title="FEMTO Bearing (PRONOSTIA), IEEE PHM 2012 Prognostic Challenge",
        page="https://www.nasa.gov/ames/intelligent-systems/pcoe/datasets/",
        licence=None,
        publishable=False,
        citation="P. Nectoux, R. Gouriveau, K. Medjaher, E. Ramasso, B. Morello, N. Zerhouni, C. Varnier. PRONOSTIA: "
        "An Experimental Platform for Bearings Accelerated Life Test. IEEE International Conference on Prognostics and "
        "Health Management, Denver, CO, USA, 2012.",
    )

    def __init__(self, params: Params) -> None:
        self.params = params

    def geometry(self, bearing: str) -> Geometry | None:
        return _GEOMETRY

    def files(self) -> Sequence[RemoteFile]:
        return (_FILES[self.params.source],)

    def convert(self, raw: Path, sink: RecordSink) -> None:
        with ZipFile(raw / self.files()[0].name) as whole:
            if self.params.source == "github":
                _convert(whole, sink)
                return
            with whole.open(_INNER) as inner, ZipFile(inner) as sets:
                for name in _SETS:
                    with ZipFile(BytesIO(sets.read(name))) as archive:
                        _convert(archive, sink)


def _convert(archive: ZipFile, sink: RecordSink) -> None:
    names: defaultdict[str, dict[int, str]] = defaultdict(dict)
    for name in files_in(archive):
        if found := _NAME.fullmatch(name):
            names[found[1]][int(found[2]) - 1] = name
    for bearing, records in sorted(names.items()):
        if not pending(sink, bearing):
            continue
        matrix = Matrix(_RECORDS[bearing], _SAMPLES, 2, np.float32)
        for record, name in records.items():
            text = archive.read(name)
            separator = ";" if b";" in text[:100] else ","  # one of the bearings has another
            values = numbers(name, text, separator, 6)  # hour, minute, second, microsecond and the two signals
            matrix.put(name, record, values[:, 4:].astype(np.float32), text)
        matrix.finish()
        rpm, newtons = _CONDITIONS[bearing[0]]
        row = shared(
            trial=bearing,
            bearing=f"femto/{bearing}",
            condition=f"{rpm} rpm, {newtons} N",
            channels=("horizontal", "vertical"),
            samples=_SAMPLES,
            rate_hz=_RATE_HZ,
            unit="g",
            speed_hz=rpm / 60,
            load_n=float(newtons),
        )
        minutes = np.arange(len(matrix.sha256), dtype=np.float64) * _MINUTES
        sink.trial(bearing, matrix.samples, life(row, minutes, matrix.sha256, failed=True))


def build(params: Params) -> DatasetSource:
    return Femto(params)
