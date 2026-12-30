"""The seven public datasets once they are converted, against what is known of each one.

They are skipped where the files are not there, as in GitHub. `NEUROPHM_DATA` says where to look for them.
"""

import polars as pl
import pytest

from datasets.originals import FEMTO_CUTS, PUBLIC, named_in_the_splits
from neurophm.config import data_folder
from neurophm.datasets._store import Store

LEARNING = ("1_1", "1_2", "2_1", "2_2", "3_1", "3_2")  # the bearings that the challenge of FEMTO gave whole


@pytest.fixture(params=[name.replace("_", "-") for name in PUBLIC])
def store(request: pytest.FixtureRequest) -> Store:
    return whole(request.param)


def whole(dataset: str) -> Store:
    """If a conversion is half done or somebody changed its files, the test fails."""
    if not (data_folder() / dataset).exists():
        pytest.skip(f"`neurophm convert {dataset}` has not been run")
    return Store(dataset)


def records(dataset: str) -> dict[str, int]:
    """How many each trial has."""
    counted = whole(dataset).table.group_by("trial").agg(pl.col("row").n_unique())
    return dict(counted.iter_rows())


def test_ims_has_every_record_also_the_ones_that_its_document_forgets() -> None:
    assert records("ims") == {"1": 2156, "2": 984, "3": 6324}


def test_femto_has_the_whole_lives_and_not_what_the_challenge_cut() -> None:
    found = records("femto")
    assert len(found) == 17
    assert sum(found[bearing] for bearing in LEARNING) == 7534
    assert sum(found.values()) == 7534 + 17_355


def test_femto_has_left_what_the_challenge_published() -> None:
    """At the moment when it cut each life. Nobody has explained the difference in 1_4."""
    lives = whole("femto").table.select("trial", "index", "remaining_minutes")
    left = {(trial, index): minutes * 60 for trial, index, minutes in lives.iter_rows()}
    for bearing, (shown, published) in FEMTO_CUTS.items():
        assert left[bearing, shown - 1] == pytest.approx(2890 if bearing == "1_4" else published)


def test_xjtu_sy_has_every_minute() -> None:
    assert (len(records("xjtu-sy")), sum(records("xjtu-sy").values())) == (15, 9216)


def test_hust_and_uored_have_every_recording() -> None:
    assert set(records("hust").values()) == set(records("uored").values()) == {3}
    assert (len(records("hust")), len(records("uored"))) == (33, 20)


def test_paderborn_has_the_records_that_its_document_says() -> None:
    assert records("paderborn-ldm") == {"B01": 377, "B03": 614, "B05": 572, "B11": 1953, "B12": 767}


def test_cmapss_has_every_engine() -> None:
    engines = whole("cmapss").table.group_by("trial").agg(pl.col("bearing").n_unique())
    found: dict[str, int] = dict(engines.iter_rows())
    assert sum(count for trial, count in found.items() if trial.endswith("train")) == 709
    assert sum(count for trial, count in found.items() if trial.endswith("test")) == 707


def test_no_record_is_a_copy_of_another(store: Store) -> None:
    originals = store.table.unique(["trial", "row"])
    assert originals["sha256"].n_unique() == len(originals)


def test_the_time_grows_and_the_life_ends_in_the_last_valid_record(store: Store) -> None:
    lives = store.table.group_by("bearing", maintain_order=True).agg(
        pl.col("minute").diff().min().alias("step"),
        pl.col("remaining_minutes").filter("valid").last().alias("left"),
        pl.col("failed").first(),
    )
    assert (lives["step"].drop_nulls() > 0).all()
    ended = lives.filter(pl.col("failed").is_not_null() & ~pl.col("bearing").str.contains("cmapss/.*-test-"))
    assert (ended["left"] == 0).all()
    assert lives.filter(pl.col("failed").is_null())["left"].null_count() == len(lives) - lives["failed"].count()


def test_the_splits_only_name_what_is_there(store: Store) -> None:
    names = named_in_the_splits(store.dataset)
    assert store.dataset == "cmapss" or names, "C-MAPSS has its own splits"
    store.bearings(names)
