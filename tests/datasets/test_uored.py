"""UORED-VAFCLS: what gives the answer away without looking at the vibration."""

from pathlib import Path

import numpy as np
import pytest

from datasets.originals import converted, matlab, named_in_the_splits, records
from neurophm.contracts.faults import PARTS
from neurophm.datasets import uored
from neurophm.datasets._store import Store
from neurophm.signal.level import rms

OFFSET = 50.0  # metres per second squared, as in the bearings with a damaged inner race


def vibration(name: str) -> np.ndarray:
    return np.random.default_rng([ord(letter) for letter in name]).normal(0, 3, 40)


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Store:
    """Accelerometer, microphone, speed, load and temperature. The bearings with a damaged ball had no load."""
    monkeypatch.setattr(uored, "_SAMPLES", 40)
    for file in uored.build(uored.Params()).files():
        path = tmp_path / file.name
        path.parent.mkdir(exist_ok=True)
        table = np.zeros((40, 5))
        table[:, 0] = vibration(path.stem) + OFFSET
        table[:, 1] = 7
        table[0, 2:4] = (1720, 0) if path.stem.startswith("B") else (1800, 400)
        path.write_bytes(matlab(**{path.stem: table}))
    return converted("uored", tmp_path, tmp_path)


def test_each_bearing_is_there_before_and_after(store: Store) -> None:
    assert len(store.table) == 60
    assert set(store.table["bearing"]) == named_in_the_splits("uored")
    states = records(store, "uored/17")
    assert states["damaged"].to_list() == [False, True, True]
    assert states["minute"].to_list() == pytest.approx([0, 40 / 42_000 / 60, 80 / 42_000 / 60])
    assert states.select(PARTS).rows() == [(False,) * 4, (False, False, False, True), (False, False, False, True)]
    broken = [records(store, f"uored/{number}").select(PARTS).row(2).index(True) for number in range(1, 21)]
    assert [PARTS[part] for part in broken[::5]] == ["inner_race", "outer_race", "ball", "cage"]
    assert broken == [part for part in broken[::5] for _ in range(5)]


def test_the_offset_of_the_sensor_is_kept_and_does_not_reach_the_level(store: Store) -> None:
    signal = store.signal(records(store, "uored/1")["at"][1])
    assert signal.unit == "g"
    assert signal.samples.mean() == pytest.approx((vibration("I_1_1").mean() + OFFSET) / 9.80665)
    assert rms(signal) == pytest.approx([vibration("I_1_1").std() / 9.80665], rel=1e-5)


def test_the_speed_does_not_say_which_part_is_damaged(store: Store) -> None:
    """The one that was noted is lower with a damaged ball. So is the load, and that one cannot be hidden."""
    assert store.table["speed_hz"].unique().to_list() == [1750 / 60]
    assert records(store, "uored/11")["load_n"].to_list() == [400, 0, 0]


def test_only_the_accelerometer_is_kept(store: Store) -> None:
    assert store.table["channels"].explode().unique().to_list() == ["accelerometer"]
    assert np.load(store.folder / "signals" / "1.npy").shape == (3, 40, 1)
