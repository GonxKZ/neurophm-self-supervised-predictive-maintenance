"""FEMTO: a bearing with another separator, clocks that are wrong and a folder that repeats what another has."""

from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

from datasets.originals import FEMTO_CUTS, converted, packed, records
from neurophm.datasets import femto
from neurophm.datasets._store import Store

CLOCKS = ["9,39,39", "9,39,49", "6,12,20"]  # the third one goes back three hours
VALUES = np.random.default_rng(0).integers(-900, 900, (5, 8, 2)) / 1000  # g, with the three decimals of the original


def record(values: np.ndarray, clock: str = "9,39,39", separator: str = ",") -> bytes:
    lines = [f"{clock},{65664 + 39 * k},{h:.3f},{v:.3f}\n" for k, (h, v) in enumerate(values.tolist())]
    return "".join(lines).replace(",", separator).encode()


@pytest.fixture
def originals(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Both copies: the one of NASA, which has archives inside archives, and the one of GitHub."""
    monkeypatch.setattr(femto, "_SAMPLES", 8)
    monkeypatch.setattr(femto, "_RECORDS", {"1_1": 3, "1_4": 2})
    learning = {f"Learning_set/Bearing1_1/acc_0000{k + 1}.csv": record(VALUES[k], CLOCKS[k]) for k in (2, 0, 1)}
    learning["Learning_set/Bearing1_1/temp_00001.csv"] = b"9,39,39,65664,21.3\n"
    whole = {f"Full_Test_Set/Bearing1_4/acc_0000{k + 1}.csv": record(VALUES[3 + k], separator=";") for k in range(2)}
    beginning = {"Test_set/Bearing1_4/acc_00001.csv": record(VALUES[3])}
    sets = {"Test_set.zip": beginning, "Training_set.zip": learning, "Validation_Set.zip": whole}
    inner = packed({name: packed(files) for name, files in sets.items()})
    (tmp_path / "10._FEMTO_Bearing.zip").write_bytes(packed({"10. FEMTO Bearing/FEMTOBearingDataSet.zip": inner}))
    together = {f"ieee-phm-2012/{name}": text for files in sets.values() for name, text in files.items()}
    (tmp_path / "ieee-phm-2012-data-challenge-dataset.zip").write_bytes(packed(together))
    return tmp_path


@pytest.fixture(params=["nasa", "github"])
def store(originals: Path, request: pytest.FixtureRequest) -> Store:
    return converted("femto", originals, originals / "converted", source=request.param)


def test_both_separators_give_the_same_numbers(store: Store) -> None:
    np.testing.assert_array_equal(np.load(store.folder / "signals" / "1_1.npy"), VALUES[:3].astype(np.float32))
    np.testing.assert_array_equal(np.load(store.folder / "signals" / "1_4.npy"), VALUES[3:].astype(np.float32))


def test_the_time_comes_from_the_number_and_not_from_the_clock(store: Store) -> None:
    minutes = records(store, "femto/1_1")["minute"].to_list()
    assert minutes == pytest.approx([0, 1 / 6, 2 / 6])
    assert all(before < after for before, after in pairwise(minutes))


def test_the_folder_that_repeats_another_is_not_read(store: Store) -> None:
    assert store.table["trial"].unique().sort().to_list() == ["1_1", "1_4"]
    assert store.table["sha256"].n_unique() == 5


def test_nobody_says_what_broke(store: Store) -> None:
    life = records(store, "femto/1_4")
    assert life["failed"].to_list() == [True, True]
    assert life["damaged"].null_count() == 2
    assert life["remaining_minutes"].to_list() == pytest.approx([1 / 6, 0])
    signal = store.signal(life["at"][0])
    assert (signal.unit, signal.speed_hz, signal.load_n) == ("g", 30, 4000)


def test_the_two_copies_give_the_same_store(originals: Path) -> None:
    stores = [converted("femto", originals, originals / name, source=name) for name in ("nasa", "github")]
    assert stores[0].sha256 == stores[1].sha256


def test_what_was_left_when_the_challenge_cut_each_life_is_what_it_published() -> None:
    """Except in one bearing, where the files last 2,890 seconds more and the challenge said 339."""
    lengths = vars(femto)["_RECORDS"]
    left = {bearing: (lengths[bearing] - shown) * 10 for bearing, (shown, _) in FEMTO_CUTS.items()}
    assert {bearing for bearing, (_, published) in FEMTO_CUTS.items() if left[bearing] != published} == {"1_4"}
    assert left["1_4"] == 2890
