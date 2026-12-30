"""What the seven public datasets have in common: their geometry, their terms and what they do with a hostile file."""

import io
from dataclasses import astuple
from pathlib import Path

import numpy as np
import pytest

from datasets.originals import PUBLIC, named_in_the_splits
from neurophm.components import create
from neurophm.config import Choice
from neurophm.contracts.datasets import DatasetSource
from neurophm.datasets import femto, paderborn_ldm, xjtu_sy
from neurophm.datasets._store import StoreWriter

# Times that a defect strikes in each turn: outer race, inner race, ball and cage. The ball hits both races, so its
# order is twice the one that is usually published. Worked out apart from this code, from the measures of each bearing
ORDERS = {
    "ims/1-3": (7.092, 8.908, 2 * 4.197, 0.443),
    "femto/1_1": (5.611, 7.389, 2 * 3.589, 0.432),
    "xjtu-sy/3_2": (3.083, 4.917, 2 * 2.067, 0.385),
    "hust/6204-healthy": (3.093, 4.907, 2 * 2.091, 0.387),
    "hust/6205-inner-ball": (3.588, 5.412, 2 * 2.367, 0.399),
    "hust/6206-ball": (3.620, 5.380, 2 * 2.458, 0.402),
    "hust/6207-outer": (3.575, 5.425, 2 * 2.329, 0.397),
    "hust/6208-inner": (3.600, 5.400, 2 * 2.400, 0.400),
    "uored/20": (3.050, 4.950, 2 * 1.986, 0.381),
    "paderborn-ldm/B12": (8.649, 10.351, 2 * 5.537, 0.455),
}


def source(name: str, **params: str) -> DatasetSource:
    return create("datasets", Choice(name=name, params=dict(params)), DatasetSource)


@pytest.mark.parametrize(("bearing", "orders"), ORDERS.items())
def test_the_geometry_gives_the_orders_of_the_faults(bearing: str, orders: tuple[float, ...]) -> None:
    geometry = source(bearing.partition("/")[0].replace("-", "_")).geometry(bearing)
    assert geometry is not None
    np.testing.assert_allclose(astuple(geometry.orders()), orders, atol=1.1e-3)


def test_only_what_has_a_free_licence_can_be_published() -> None:
    licences = {name: (source(name).info.licence, source(name).info.publishable) for name in PUBLIC}
    free = {"hust", "uored", "paderborn_ldm"}
    assert licences == {name: ("CC BY 4.0", True) if name in free else (None, False) for name in PUBLIC}


@pytest.mark.parametrize("name", PUBLIC)
def test_no_file_appears_twice_and_all_travel_protected(name: str) -> None:
    files = source(name).files()
    assert files
    assert len({file.name for file in files}) == len({file.sha256 for file in files}) == len(files)
    assert all(file.url.startswith("https://") for file in files)


def test_the_splits_name_the_trials_that_are_converted() -> None:
    """Here are the ones with a table of trials. The tests of the other three look at what comes out of them."""
    for module, table in ((femto, "_RECORDS"), (xjtu_sy, "_BEARINGS"), (paderborn_ldm, "_TRIALS")):
        info = source(module.__name__.rsplit(".", 1)[1]).info
        assert named_in_the_splits(info.name) == {f"{info.name}/{trial}" for trial in vars(module)[table]}


def trap(mark: Path) -> bytes:
    """What a file could hide from whoever loads it with pickle: an order. This one makes a folder."""
    return f"cposix\nmkdir\n(V{mark}\ntR.".encode()


def test_the_trap_works(tmp_path: Path) -> None:
    np.load(io.BytesIO(trap(tmp_path / "mark")), allow_pickle=True)
    assert (tmp_path / "mark").exists()


@pytest.mark.parametrize(("name", "params"), [*((name, {}) for name in PUBLIC), ("femto", {"source": "github"})])
def test_nothing_of_a_hostile_original_runs(name: str, params: dict[str, str], tmp_path: Path) -> None:
    """The order `convert` rejects it sooner, because its fingerprint is another. This is what is left if it did not."""
    built = source(name, **params)
    for file in built.files():
        path = tmp_path / "originals" / file.name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(trap(tmp_path / "mark"))
    writer = StoreWriter(built.info.name, tmp_path)
    with pytest.raises(Exception, match=r"."):
        built.convert(tmp_path / "originals", writer)
    assert not (tmp_path / "mark").exists()
    assert not list(tmp_path.rglob("*.npy"))
