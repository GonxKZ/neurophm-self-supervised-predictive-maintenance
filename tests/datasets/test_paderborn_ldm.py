"""Paderborn LDM: a speed that changes in each record, irregular times and a trial that did not end in a failure."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from datasets.originals import converted, matlab, packed, records
from neurophm.contracts.faults import PARTS
from neurophm.datasets import paderborn_ldm
from neurophm.datasets._store import Store

TIMES = ["22-Nov-2021 11:06:32", "22-Nov-2021 11:06:45", "22-Nov-2021 11:25:52", "22-Nov-2021 11:26:04"]
SPEEDS = [750.6, 2310.5, 1502.25, 2998.0]  # rpm
LOADS = [2491.7, 3012.0, 2600.5, 3790.0]  # newtons
SIZES = {"B05": 128, "B11": 64}  # samples: they changed the rate
VOLTS = np.random.default_rng(0).normal(0, 0.1, (4, 128, 2))


def trial(name: str, digits: int) -> bytes:
    """The files of the archive, stored from the last one to the first."""
    header = (
        "Time,setDynLoad / N,peak_dynLoad / N,setStatLoad / N,meanAbs_statLoad / N,setSpeed / rpm,meanAbs_speed / rpm"
    )
    lines = [f"{time},0,27.4,2500,{load},750,{speed}" for time, speed, load in zip(TIMES, SPEEDS, LOADS, strict=True)]
    files = {
        f"{name}/{name}_log.pdf": b"nobody reads it",
        f"{name}/{name}_operatingConditions.csv": "\r\n".join([header, *lines, ""]).encode(),
    }
    for number in range(4, 0, -1):
        rear, frontal = VOLTS[number - 1, : SIZES[name]].T
        content = matlab(accHorizRear_A=rear[:, None], accHorizFrontal_C=frontal[:, None], measTime=np.zeros((9, 1)))
        files[f"{name}/vibrationData/data_{name}_M{number:0{digits}}.mat"] = content
    return packed(files)


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Store:
    trials = vars(paderborn_ldm)["_TRIALS"]
    monkeypatch.setattr(paderborn_ldm, "_TRIALS", {name: replace(trials[name], records=4) for name in SIZES})
    monkeypatch.setattr(paderborn_ldm, "_SECONDS", 0.001)
    (tmp_path / "B05.zip").write_bytes(trial("B05", digits=4))
    (tmp_path / "B11.zip").write_bytes(trial("B11", digits=5))
    return converted("paderborn_ldm", tmp_path, tmp_path)


@pytest.mark.parametrize("name", SIZES)
def test_the_signal_is_in_g_and_in_order(store: Store, name: str) -> None:
    life = records(store, f"paderborn-ldm/{name}")
    assert life["channels"].to_list() == [["rear", "frontal"]] * 4
    for record, at in enumerate(life["at"]):
        signal = store.signal(at)
        assert (signal.unit, signal.rate_hz) == ("g", SIZES[name] * 1000)
        np.testing.assert_allclose(signal.samples, 10 * VOLTS[record, : SIZES[name]].T, rtol=1e-6)


def test_each_record_has_the_speed_and_the_load_that_were_measured(store: Store) -> None:
    life = records(store, "paderborn-ldm/B11")
    assert life["speed_hz"].to_list() == pytest.approx([speed / 60 for speed in SPEEDS])
    assert life["load_n"].to_list() == pytest.approx(LOADS)


def test_the_time_is_that_of_the_table_without_the_stops(store: Store) -> None:
    minutes = [0, 13 / 60, 13 / 60 + 10, 13 / 60 + 10.2]  # the pause of nineteen minutes counts as ten
    assert records(store, "paderborn-ldm/B05")["minute"].to_list() == pytest.approx(minutes)


def test_the_trial_that_an_error_ended_is_not_a_failure(store: Store) -> None:
    """They found a damaged ball when they took it apart, but nothing says how long it would have lasted."""
    stopped, failed = (records(store, f"paderborn-ldm/{name}") for name in ("B05", "B11"))
    assert stopped["failed"].to_list() == [False] * 4
    assert stopped.select(PARTS).row(-1) == (False, False, True, False)
    assert failed["failed"].to_list() == [True] * 4
    assert failed.select(PARTS).row(-1) == (True, True, True, False)
    assert stopped["remaining_minutes"][-1] == failed["remaining_minutes"][-1] == 0


def test_five_of_the_seventeen_trials_are_used() -> None:
    files = paderborn_ldm.build(paderborn_ldm.Params()).files()
    assert [file.name for file in files] == ["B01.zip", "B03.zip", "B05.zip", "B11.zip", "B12.zip"]
    assert all("/10868257/files/" in file.url for file in files)
