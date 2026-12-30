"""HUST: a variable that sounds like a sampling rate and is not, and recordings that do not last the same."""

from pathlib import Path

import numpy as np
import pytest

from datasets.originals import converted, matlab, named_in_the_splits, records
from neurophm.contracts.faults import PARTS
from neurophm.datasets import hust
from neurophm.datasets._store import Store

SHAFT = {"0": 25.0, "2": 24.1, "4": 22.5}  # Hz, less with more load
LENGTHS = {"OB402": 24, "OB400": 90, "IB600": 110, "IB602": 101}  # samples; the others have a hundred


def recording(name: str) -> np.ndarray:
    """[samples, 1] Different in each file."""
    return np.random.default_rng([ord(letter) for letter in name]).normal(0, 1, (LENGTHS.get(name, 100), 1))


@pytest.fixture
def store(tmp_path: Path) -> Store:
    """Every file of the list, much shorter than the original."""
    for file in hust.build(hust.Params()).files():
        name = file.name.removesuffix(".mat")
        (tmp_path / file.name).write_bytes(matlab(data=recording(name), fs=SHAFT[name[-1]], rpm="rubbish"))
    return converted("hust", tmp_path, tmp_path)


def test_every_file_of_the_list_is_a_record(store: Store) -> None:
    assert len(store.table) == 99
    assert set(store.table["bearing"]) == named_in_the_splits("hust")


def test_the_variable_fs_is_the_speed_of_the_shaft(store: Store) -> None:
    loads = records(store, "hust/6205-ball")
    assert loads["condition"].to_list() == ["0 W", "200 W", "400 W"]
    assert loads["speed_hz"].to_list() == list(SHAFT.values())
    assert loads["rate_hz"].to_list() == [51_200] * 3


@pytest.mark.parametrize(
    ("bearing", "letters", "lengths"),
    [("hust/6204-outer-ball", "OB4", [90, 24, 100]), ("hust/6206-inner-ball", "IB6", [110, 101, 100])],
)
def test_each_recording_is_read_whole_and_without_what_fills_it(
    store: Store, bearing: str, letters: str, lengths: list[int]
) -> None:
    """Nine of the originals are shorter than the others, and another nine, longer."""
    loads = records(store, bearing)
    assert loads["samples"].to_list() == lengths
    assert loads["minute"].to_list() == pytest.approx([0, lengths[0] / 51_200 / 60, sum(lengths[:2]) / 51_200 / 60])
    for at, load in zip(loads["at"], ("00", "02", "04"), strict=True):
        np.testing.assert_array_equal(store.signal(at).samples, recording(letters + load).T.astype(np.float32))


def test_each_kind_of_damage_has_its_parts(store: Store) -> None:
    damage = {
        "healthy": (False, False, False, False),
        "inner": (False, True, False, False),
        "outer": (True, False, False, False),
        "ball": (False, False, True, False),
        "inner-ball": (False, True, True, False),
        "inner-outer": (True, True, False, False),
        "outer-ball": (True, False, True, False),
    }
    for name, parts in damage.items():
        loads = records(store, f"hust/6207-{name}")
        assert loads.select(PARTS).unique().rows() == [parts]
        assert loads["damaged"].to_list() == [any(parts)] * 3


def test_nothing_of_it_is_a_life(store: Store) -> None:
    assert store.table["remaining_minutes"].null_count() == store.table["failed"].null_count() == 99
