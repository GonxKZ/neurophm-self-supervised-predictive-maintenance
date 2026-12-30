"""XJTU-SY: fifteen bearings that ran until they broke, in three conditions, with what broke in each of them.

It is a RAR of six volumes with a text file for each minute. Their names are numbers without zeros on the left, so in
alphabetical order the tenth minute would come right after the first.
"""

from collections.abc import Sequence
from pathlib import Path, PurePosixPath

import numpy as np

from neurophm.config import Strict
from neurophm.contracts.datasets import DatasetInfo, DatasetSource, RecordSink, RemoteFile
from neurophm.contracts.faults import PARTS, Part
from neurophm.contracts.signals import Geometry
from neurophm.datasets._archives import SevenZip
from neurophm.datasets._store import pending
from neurophm.datasets._trials import Matrix, life, numbers, shared

_VOLUMES = (
    ("58qg5pjkqq5t26r", 744_488_960, "c500657353f089a4ab50212ff4ddfc7b982729e92e2b127440c8ad881d80b968"),
    ("sqbsl8ja9c9e84x", 744_488_960, "4dfa6286a8e9c7cec1e925b347642349f36e27ab3f703c90d1d08977b7b4f61f"),
    ("fj8e74g01vwn5hy", 744_488_960, "6929f531284f79e0209246b4ee23b23dd8d4faac1c0c3ff8fb131cda4a18bd3a"),
    ("domu7dirov1wjc8", 744_488_960, "2245825acd29bed3b95e7a77879a3fbadf20f4ad4f99486384c714174621597d"),
    ("n5ozw16n3wqgdaw", 744_488_960, "e1b0a41a32b865e48ea7981c56f952a960d94335f3496b72eb4a65932f1671bd"),
    ("ts2majip39fcnq1", 722_155_640, "df1854821a9d481104476379f7bc045ea1e101427c6e36145cd7677dc7c4a684"),
)
_FILES = tuple(
    RemoteFile(
        name=f"XJTU-SY_Bearing_Datasets.part{number:02}.rar",
        url=f"https://www.mediafire.com/file/{key}/XJTU-SY_Bearing_Datasets.part{number:02}.rar/file",
        bytes=size,
        sha256=sha256,
    )
    for number, (key, size, sha256) in enumerate(_VOLUMES, 1)
)
_GEOMETRY = Geometry(elements=8, diameter=7.92, pitch=34.55)  # LDK UER204
_CONDITIONS = {"1": (35.0, 12), "2": (37.5, 11), "3": (40.0, 10)}  # Hz and kilonewtons
_SAMPLES, _RATE_HZ = 32_768, 25_600.0
_BEARINGS: dict[str, tuple[int, tuple[Part, ...]]] = {  # records, and what broke
    "1_1": (123, ("outer_race",)),
    "1_2": (161, ("outer_race",)),
    "1_3": (158, ("outer_race",)),
    "1_4": (122, ("cage",)),
    "1_5": (52, ("inner_race", "outer_race")),
    "2_1": (491, ("inner_race",)),
    "2_2": (161, ("outer_race",)),
    "2_3": (533, ("cage",)),
    "2_4": (42, ("outer_race",)),
    "2_5": (339, ("outer_race",)),
    "3_1": (2538, ("outer_race",)),
    "3_2": (2496, PARTS),
    "3_3": (371, ("inner_race",)),
    "3_4": (1515, ("inner_race",)),
    "3_5": (114, ("outer_race",)),
}


class Params(Strict):
    """There is nothing to choose."""


class XjtuSy:
    info = DatasetInfo(
        name="xjtu-sy",
        title="XJTU-SY Bearing Datasets, Xi'an Jiaotong University and Changxing Sumyoung Technology",
        page="https://biaowang.tech/xjtu-sy-bearing-datasets/",
        licence=None,
        publishable=False,
        citation="B. Wang, Y. Lei, N. Li, N. Li. A Hybrid Prognostics Approach for Estimating Remaining Useful Life of "
        "Rolling Element Bearings. IEEE Transactions on Reliability 69(1), 401-412, 2020. doi:10.1109/TR.2018.2882682",
    )

    def geometry(self, bearing: str) -> Geometry | None:
        return _GEOMETRY

    def files(self) -> Sequence[RemoteFile]:
        return _FILES

    def convert(self, raw: Path, sink: RecordSink) -> None:
        archive = SevenZip(raw / _FILES[0].name)  # 7-Zip finds the other volumes by their names
        for bearing, (records, broken) in _BEARINGS.items():
            if not pending(sink, bearing):
                continue
            hertz, load = _CONDITIONS[bearing[0]]
            matrix = Matrix(records, _SAMPLES, 2, np.float32)
            for name, text in archive.read(f"XJTU-SY_Bearing_Datasets/{hertz:g}Hz{load}kN/Bearing{bearing}"):
                minute = int(PurePosixPath(name).stem) - 1
                matrix.put(name, minute, numbers(name, text, ",", 2, header=True).astype(np.float32), text)
            matrix.finish()
            row = shared(
                trial=bearing,
                bearing=f"xjtu-sy/{bearing}",
                condition=f"{hertz:g} Hz, {load} kN",
                channels=("horizontal", "vertical"),
                samples=_SAMPLES,
                rate_hz=_RATE_HZ,
                unit="g",
                speed_hz=hertz,
                load_n=load * 1000.0,
            )
            rows = life(row, np.arange(records, dtype=np.float64), matrix.sha256, failed=True, broken=broken)
            sink.trial(bearing, matrix.samples, rows)


def build(params: Params) -> DatasetSource:
    return XjtuSy()
