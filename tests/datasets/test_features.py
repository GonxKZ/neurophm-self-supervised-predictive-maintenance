"""Tables with one vector per record and channel, which know what they were made from."""

from pathlib import Path

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from neurophm.config import UserError
from neurophm.datasets import _features
from neurophm.datasets._features import read_features, write_features
from neurophm.datasets._store import Store
from neurophm.files import sha256_of
from support import life, store_of, values_of

VALUES = {
    (0, "h"): {"rms": 1.0, "kurtosis": 3.0},
    (0, "v"): {"rms": 2.0, "kurtosis": 4.0},
    (1, "h"): {"rms": 5.0, "kurtosis": float("nan")},
    (1, "v"): {"rms": 6.0, "kurtosis": 7.0},
}


@pytest.fixture
def store(tmp_path: Path) -> Store:
    return store_of(tmp_path, {"1": life("1", 2)})


def test_a_table_is_read_as_it_was_written_whatever_the_order_of_its_rows(store: Store) -> None:
    table = values_of(store, VALUES)
    written = write_features(store, "indicators", table.reverse(), {"by": "hand"})
    found = read_features(store, "indicators")
    assert_frame_equal(found.table, table)
    assert_frame_equal(written.table, table)
    assert found.names == written.names == ("kurtosis",)  # the RMS has amplitude, so it is never an input
    assert found.sha256 == written.sha256 == sha256_of(store.folder / "features" / "indicators.parquet")


def test_the_file_says_what_the_values_depend_on(store: Store) -> None:
    write_features(store, "latent", values_of(store, VALUES), {"encoder": "abc"})
    metadata = pl.read_parquet_metadata(store.folder / "features" / "latent.parquet")
    assert metadata["encoder"] == "abc"
    assert metadata["store"] == store.sha256


@pytest.mark.parametrize("change", ["missing", "repeated", "unknown"])
def test_every_record_and_channel_is_there_once(store: Store, change: str) -> None:
    table = values_of(store, VALUES)
    broken = {
        "missing": table.head(3),
        "repeated": pl.concat([table.head(3), table.head(1)]),
        "unknown": table.with_columns(channel=pl.col("channel").replace("v", "z")),
    }[change]
    with pytest.raises(ValueError, match="indicators: expected 4 rows, one for each record and channel of toy"):
        write_features(store, "indicators", broken, {})
    assert not (store.folder / "features").exists()


def test_a_table_made_from_other_files_is_rejected(tmp_path: Path, store: Store) -> None:
    write_features(store, "indicators", values_of(store, VALUES), {})
    longer = store_of(tmp_path, {"1": life("1", 3)})  # the dataset was converted again
    with pytest.raises(UserError, match=r"indicators.parquet was made from other files of toy"):
        read_features(longer, "indicators")


def test_a_table_made_with_other_parameters_is_rejected(store: Store, monkeypatch: pytest.MonkeyPatch) -> None:
    write_features(store, "indicators", values_of(store, VALUES), {})
    monkeypatch.setattr(_features, "signal_version", lambda: "another")
    with pytest.raises(UserError, match=r"indicators.parquet was made with another definition of the signal"):
        read_features(store, "indicators")


def test_a_table_that_is_not_there_says_where_it_should_be(store: Store) -> None:
    with pytest.raises(UserError, match=r"toy has no table 'indicators': .*features/indicators.parquet does not exist"):
        read_features(store, "indicators")
