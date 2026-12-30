"""XJTU-SY: files whose names are numbers, and what broke in each bearing."""

from pathlib import Path

import numpy as np
import pytest

from datasets.originals import converted, packed, records, text
from neurophm.contracts.faults import PARTS
from neurophm.datasets import xjtu_sy
from neurophm.datasets._store import Store

VALUES = np.random.default_rng(0).integers(-900, 900, (12, 16, 2)) / 1000  # g
HEADER = b"Horizontal_vibration_signals,Vertical_vibration_signals\r\n"


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Store:
    monkeypatch.setattr(xjtu_sy, "_SAMPLES", 16)
    monkeypatch.setattr(xjtu_sy, "_BEARINGS", {"1_1": (12, ("outer_race",)), "3_2": (2, PARTS)})
    names = [f"XJTU-SY_Bearing_Datasets/35Hz12kN/Bearing1_1/{minute}.csv" for minute in range(1, 13)]
    files = {name: HEADER + text(VALUES[k], ",") for k, name in enumerate(names)}
    files |= {f"XJTU-SY_Bearing_Datasets/40Hz10kN/Bearing3_2/{k}.csv": HEADER + text(-VALUES[k], ",") for k in (1, 2)}
    in_order = {name: files[name] for name in sorted(files)}  # that of the original: 1, 10, 11, 12, 2, 3...
    (tmp_path / "XJTU-SY_Bearing_Datasets.part01.rar").write_bytes(packed(in_order))
    return converted("xjtu_sy", tmp_path, tmp_path)


def test_the_tenth_minute_does_not_come_after_the_first(store: Store) -> None:
    np.testing.assert_array_equal(np.load(store.folder / "signals" / "1_1.npy"), VALUES.astype(np.float32))
    life = records(store, "xjtu-sy/1_1")
    assert life["minute"].to_list() == list(range(12))
    assert life["remaining_minutes"].to_list() == list(range(11, -1, -1))


def test_what_broke_is_known_at_the_end(store: Store) -> None:
    life = records(store, "xjtu-sy/1_1")
    assert life["damaged"].to_list() == [None] * 11 + [True]
    assert life.select(PARTS).row(-1) == (True, False, False, False)
    assert records(store, "xjtu-sy/3_2").select(PARTS).row(-1) == (True, True, True, True)


def test_each_condition_has_its_speed_and_its_load(store: Store) -> None:
    signals = [store.signal(records(store, f"xjtu-sy/{bearing}")["at"][0]) for bearing in ("1_1", "3_2")]
    assert [(signal.speed_hz, signal.load_n, signal.unit) for signal in signals] == [(35, 12e3, "g"), (40, 10e3, "g")]
