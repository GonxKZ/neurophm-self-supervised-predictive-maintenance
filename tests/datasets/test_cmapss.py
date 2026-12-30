"""C-MAPSS: engines instead of bearings, and lives that are cut before the failure."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from datasets.originals import converted, packed, records
from neurophm.datasets import cmapss
from neurophm.datasets._store import Store

FLIGHTS = {"train": (3, 2), "test": (2, 4)}  # of each engine
LEFT = (7, 112)  # flights that the engines of the test could still make


def values(part: str) -> np.ndarray:
    return np.random.default_rng(len(part)).integers(-9_000_000, 9_000_000, (sum(FLIGHTS[part]), 24)) / 1000


def table(part: str, flights: Sequence[int] = ()) -> str:
    """Engine, flight and 24 values. As in the original, two spaces end each line."""
    engines = [(engine, flight) for engine, n in enumerate(FLIGHTS[part], 1) for flight in range(1, n + 1)]
    rows = zip(engines, values(part).tolist(), strict=True)
    return "".join(f"{engine} {flight} {' '.join(map(str, row))}  \n" for (engine, flight), row in rows)


def written(folder: Path, **changes: str) -> Path:
    files = {"train_FD001.txt": table("train"), "test_FD001.txt": table("test"), "RUL_FD001.txt": "7 \n112 \n"}
    files |= {f"{name}.txt": text for name, text in changes.items()}
    (folder / "CMAPSSData.zip").write_bytes(packed({name: text.encode() for name, text in files.items()}))
    return folder


@pytest.fixture(autouse=True)
def _two_engines(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cmapss, "_ENGINES", {"FD001": (2, 2)})


@pytest.fixture
def store(tmp_path: Path) -> Store:
    return converted("cmapss", written(tmp_path), tmp_path)


def test_each_flight_is_a_record_of_one_sample(store: Store) -> None:
    for part in FLIGHTS:
        stored = np.load(store.folder / "signals" / f"FD001-{part}.npy")
        np.testing.assert_array_equal(stored[:, 0, :], values(part).astype(np.float32))
    signal = store.signal(records(store, "cmapss/FD001-train-2")["at"][1])
    np.testing.assert_array_equal(signal.samples[:, 0], values("train")[4].astype(np.float32))
    assert signal.channels[:4] == ("setting_1", "setting_2", "setting_3", "sensor_1")
    assert signal.channels[-1] == "sensor_21"
    assert (signal.speed_hz, signal.unit, store.geometry("cmapss/FD001-train-2")) == (None, "unknown", None)


def test_the_engines_that_failed_have_nothing_left(store: Store) -> None:
    assert records(store, "cmapss/FD001-train-1")["remaining_minutes"].to_list() == [2, 1, 0]
    assert records(store, "cmapss/FD001-train-2")["remaining_minutes"].to_list() == [1, 0]
    assert store.table["failed"].all()


def test_the_engines_of_the_test_have_what_was_published_later(store: Store) -> None:
    assert records(store, "cmapss/FD001-test-1")["remaining_minutes"].to_list() == [8, 7]
    assert records(store, "cmapss/FD001-test-2")["remaining_minutes"].to_list() == [115, 114, 113, 112]


def test_a_copied_flight_is_noticed_under_another_number(tmp_path: Path) -> None:
    lines = table("train").splitlines()
    lines[3] = " ".join(["2 1", *lines[0].split()[2:]])
    store = converted("cmapss", written(tmp_path, train_FD001="\n".join(lines)), tmp_path)
    first, copy = (records(store, f"cmapss/FD001-train-{engine}")["sha256"][0] for engine in (1, 2))
    assert first == copy


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"train_FD001": table("train").replace("1 2 ", "1 4 ", 1)}, "the flights of engine 1 are not in order"),
        ({"train_FD001": f"{table('train')}3 1 {'0.5 ' * 24}\n"}, "flights of more than 2 engines"),
        ({"test_FD001": table("test").replace("  \n", " 0.0\n")}, "has 27 columns instead of 26"),
        ({"RUL_FD001": "7\n112\n20\n"}, r"RUL_FD001\.txt has 3 engines instead of 2"),
    ],
)
def test_what_does_not_fit_is_rejected(tmp_path: Path, changes: dict[str, str], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        converted("cmapss", written(tmp_path, **changes), tmp_path)
