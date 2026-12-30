"""Invented bearings: their physics is known, so it can be checked."""

from dataclasses import astuple
from pathlib import Path
from typing import cast

import numpy as np
import polars as pl
import pytest
from numpy.typing import NDArray
from scipy.signal import hilbert

from neurophm.components import create
from neurophm.config import Choice
from neurophm.contracts.datasets import DatasetSource
from neurophm.contracts.health import HealthRules
from neurophm.contracts.signals import Orders, Signal
from neurophm.datasets._cases import make_cases, make_history
from neurophm.datasets._features import write_levels
from neurophm.datasets._store import Store, StoreWriter
from neurophm.signal.level import rms

ORDERS = Orders(outer=3.083, inner=4.917, ball=4.133, cage=0.385)  # of an LDK UER204, from the tables of XJTU-SY


def invented(folder: Path, **params: float) -> Store:
    writer = StoreWriter("synthetic", folder)
    choice = Choice(name="synthetic", params={"bearings": 3, **params})
    create("datasets", choice, DatasetSource).convert(folder, writer)
    return writer.close()


def line(signal: Signal, order: float) -> float:
    """How many times the envelope at that order of the shaft exceeds what surrounds it."""
    assert signal.speed_hz is not None
    envelope = np.abs(cast("NDArray[np.complex128]", hilbert(signal.samples[0].astype(np.float64))))
    spectrum = np.abs(np.fft.rfft(envelope - envelope.mean()))
    orders = np.fft.rfftfreq(len(envelope), 1 / signal.rate_hz) / signal.speed_hz
    near = np.abs(orders - order) < 0.02 * order
    return float(spectrum[near].max() / np.median(spectrum[(orders > 0.5) & (orders < 10)]))


def test_a_worn_bearing_strikes_at_the_frequency_of_its_fault(tmp_path: Path) -> None:
    store = invented(tmp_path, seconds=1.0, least_minutes=60, most_minutes=80)
    faults = {"synthetic/1": "outer", "synthetic/2": "inner", "synthetic/3": "ball"}
    for bearing, fault in faults.items():
        rows = store.table.with_row_index("at").filter(pl.col("bearing") == bearing)
        young, old = (store.signal(rows["at"][k]) for k in (0, -1))
        strengths = {name: line(old, getattr(ORDERS, name)) for name in ("outer", "inner", "ball")}
        assert max(strengths, key=strengths.__getitem__) == fault
        assert strengths[fault] > 10
        assert line(young, getattr(ORDERS, fault)) < 5  # noise alone reaches three or four times the median


def test_the_geometry_gives_the_orders_of_the_faults(tmp_path: Path) -> None:
    geometry = invented(tmp_path, least_minutes=20, most_minutes=30).geometry("synthetic/1")
    assert geometry is not None
    np.testing.assert_allclose(astuple(geometry.orders()), astuple(ORDERS), atol=5e-4)


def test_the_level_is_flat_and_then_grows_until_the_end(tmp_path: Path) -> None:
    store = invented(tmp_path)
    for bearing in store.bearings(["synthetic/1", "synthetic/2", "synthetic/3"]):
        level = make_history(store, bearing, write_levels(store)).rms
        healthy = np.median(level[:15], axis=0)
        assert (np.abs(level[:30] / healthy - 1) < 0.2).all()
        assert (level[-3:] > 5 * healthy).all()


def test_every_bearing_gives_its_alarm_with_half_an_hour_left(tmp_path: Path) -> None:
    """Otherwise the demonstration could not calibrate its bound."""
    store = invented(tmp_path, bearings=8)
    names = [f"synthetic/{k}" for k in range(1, 9)]
    cases = make_cases(store, names, HealthRules(version=1), write_levels(store))
    assert len(cases) == 8
    for case in cases:
        assert case.trajectory.alarm is not None
        assert case.ending.failed
        assert case.ending.minute - case.trajectory.minutes[case.trajectory.alarm] >= 30


def test_the_same_seed_gives_the_same_files(tmp_path: Path) -> None:
    sizes = {"least_minutes": 20, "most_minutes": 30}
    prints = [invented(tmp_path / str(k), seed=seed, **sizes).sha256 for k, seed in enumerate((0, 0, 1))]
    assert prints[0] == prints[1] != prints[2]


def test_records_and_sensors_can_be_lost_without_changing_the_rest(tmp_path: Path) -> None:
    sizes = {"least_minutes": 100, "most_minutes": 120}
    whole = invented(tmp_path / "whole", **sizes)
    lossy = invented(tmp_path / "lossy", lost_records=0.3, lost_sensor=0.4, **sizes)
    kept = len(lossy.table) / len(whole.table)
    assert 0.6 < kept < 0.8
    sensors = lossy.table["channels"].list.len().to_numpy()
    assert 0.5 < np.mean(sensors == 2) < 0.7
    places = {key: at for at, key in enumerate(whole.table.select("bearing", "index").iter_rows())}
    for at, key in enumerate(lossy.table.select("bearing", "index").iter_rows()):
        left, before = lossy.signal(at), whole.signal(places[key])
        np.testing.assert_array_equal(left.samples, before.samples[: len(left.channels)])
    minutes = make_history(lossy, "synthetic/1", write_levels(lossy)).minutes
    assert np.diff(minutes).max() >= 2  # the time that passed is still the real one


def test_the_table_knows_what_was_broken_and_when(tmp_path: Path) -> None:
    rows = invented(tmp_path, least_minutes=60, most_minutes=80).table.filter(pl.col("bearing") == "synthetic/2")
    assert rows["damaged"].to_list() == sorted(rows["damaged"].to_list())  # healthy first and then damaged
    assert not rows["damaged"][0]
    assert rows["inner_race"].to_list() == rows["damaged"].to_list()
    assert not rows["outer_race"].any()
    assert rows["remaining_minutes"][-1] == 0


@pytest.mark.parametrize(
    "wrong",
    [
        {"lost_records": 1.0},
        {"bearings": 0},
        {"least_minutes": 50, "most_minutes": 40},
        {"seconds": 0.02},
        {"rate_hz": 9_000},
    ],
)
def test_impossible_parameters_are_rejected(tmp_path: Path, wrong: dict[str, float]) -> None:
    with pytest.raises(ValueError, match="datasets/synthetic"):
        invented(tmp_path, **wrong)


def test_the_level_of_the_table_is_that_of_the_signals(tmp_path: Path) -> None:
    store = invented(tmp_path, least_minutes=20, most_minutes=30)
    table = write_levels(store).table
    np.testing.assert_array_equal(table["rms"][:2], rms(store.signal(0)))
