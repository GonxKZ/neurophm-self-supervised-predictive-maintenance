"""IMS: records that are not stored in order, long stops, and a machine that is saved after it stopped."""

from dataclasses import replace
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

from datasets.originals import converted, packed, records, text
from neurophm.datasets import ims
from neurophm.datasets._store import Store

STEP = 5 / 2048  # volts
FIRST = ["2003.10.22.12.06.24", "2003.10.22.12.09.13", "2003.10.22.12.14.13"]
THIRD = [
    "2004.03.04.09.27.46",
    "2004.03.04.09.32.46",
    "2004.03.04.09.42.46",
    "2004.03.04.17.12.46",  # after a stop of seven hours and a half
    "2004.03.04.17.22.46",  # with the machine still
]


def steps(records: int, columns: int) -> np.ndarray:
    """[records, samples, columns] What the converter gave.

    With four columns, a sensor is dead in the second record, and in the last one the machine does not turn.
    """
    values = np.random.default_rng(columns).integers(-400, 400, (records, 64, columns))
    if columns == 4:
        values[1, :, 3] = 0
        values[-1] = np.arange(64)[:, None] % 2
    return values


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Store:
    """The last record of the third trial is stored after the first one, as in the original."""
    trials = vars(ims)["_TRIALS"]
    small = {"1": replace(trials["1"], records=len(FIRST)), "3": replace(trials["3"], records=len(THIRD))}
    monkeypatch.setattr(ims, "_TRIALS", small)
    monkeypatch.setattr(ims, "_SAMPLES", 64)
    first = {f"1st_test/{FIRST[k]}": text(steps(3, 8)[k] * STEP, "\t") for k in range(3)}
    third = {f"4th_test/txt/{THIRD[k]}": text(steps(5, 4)[k] * STEP, "\t") for k in (0, 4, 1, 2, 3)}
    files = {"IMS/1st_test.rar": packed(first), "IMS/3rd_test.rar": packed(third)}
    (tmp_path / "IMS.zip").write_bytes(packed(files))
    return converted("ims", tmp_path, tmp_path)


def test_the_records_go_by_the_moment_in_their_names(store: Store) -> None:
    """In the original of the third trial, the last one is in the middle of the archive."""
    np.testing.assert_array_equal(np.load(store.folder / "signals" / "3.npy"), steps(5, 4))
    minutes = records(store, "ims/3-1")["minute"].to_list()
    assert all(before < after for before, after in pairwise(minutes))


def test_a_long_stop_counts_as_ten_minutes(store: Store) -> None:
    assert records(store, "ims/3-2")["minute"].to_list() == [0, 5, 15, 25, 35]


def test_the_life_ends_before_the_machine_stops(store: Store) -> None:
    life = records(store, "ims/3-3")
    assert life["valid"].to_list() == [True, True, True, True, False]
    assert life["reason"].to_list() == [None, None, None, None, "the machine was stopped"]
    assert life["remaining_minutes"].to_list() == [25, 20, 10, 0, None]


def test_only_what_broke_is_known_and_only_at_the_end(store: Store) -> None:
    broken = records(store, "ims/3-3")
    assert broken["failed"].to_list() == [True] * 5
    assert broken["outer_race"].to_list() == [None, None, None, True, None]
    assert broken["inner_race"].to_list() == [None, None, None, False, None]
    other = records(store, "ims/3-1")
    assert other["failed"].to_list() == [False] * 5
    assert other["damaged"].null_count() == 5
    assert records(store, "ims/1-4")["ball"].to_list() == [None, None, True]


def test_the_four_bearings_share_the_records(store: Store) -> None:
    second = records(store, "ims/1-2")
    assert second["columns"].to_list() == [[2, 3]] * 3
    assert second["channels"].to_list() == [["x", "y"]] * 3
    assert second["sha256"].to_list() == records(store, "ims/1-3")["sha256"].to_list()
    assert store.table["sha256"].n_unique() == len(FIRST) + len(THIRD)


def test_the_signal_is_in_volts(store: Store) -> None:
    signal = store.signal(records(store, "ims/1-2")["at"][1])
    np.testing.assert_allclose(signal.samples, steps(3, 8)[1, :, 2:4].T * STEP, rtol=1e-6)
    assert (signal.unit, signal.rate_hz) == ("V", 20_480)


def test_a_record_that_is_missing_is_not_overlooked(
    store: Store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trials = vars(ims)["_TRIALS"]
    monkeypatch.setattr(ims, "_TRIALS", {"1": replace(trials["1"], records=4)})
    with pytest.raises(ValueError, match="1 of 4 records are missing, the first one is 3"):
        converted("ims", tmp_path, tmp_path / "again")
    monkeypatch.setattr(ims, "_TRIALS", {"1": replace(trials["1"], records=2)})
    with pytest.raises(ValueError, match=r"1st_test/2003\.10\.22\.12\.14\.13 would be record 2 of a trial with 2"):
        converted("ims", tmp_path, tmp_path / "again")
