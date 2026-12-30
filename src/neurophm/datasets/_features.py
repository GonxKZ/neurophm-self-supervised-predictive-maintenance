"""Tables with one vector per record and channel. Each file says what it was made from, and is not read otherwise."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from neurophm.config import UserError
from neurophm.datasets._store import Store
from neurophm.files import replacing, sha256_of
from neurophm.signal.definition import signal_version
from neurophm.signal.level import rms

_KEYS = ["bearing", "index", "channel"]


@dataclass(frozen=True, slots=True)
class Features:
    """One vector for each row of `Store.table` and each of its channels: the indicators, or a representation."""

    table: pl.DataFrame  # bearing, index, channel and one column per name
    names: tuple[str, ...]  # without "rms", which only the indicators carry and is never an input
    sha256: str


def write_features(store: Store, name: str, table: pl.DataFrame, source: Mapping[str, str]) -> Features:
    """`source` says what the values depend on: the version of the signal, or the fingerprint of the encoder."""
    rows = store.table.select("bearing", "index", pl.col("channels").alias("channel")).explode("channel")
    ordered = rows.join(table, on=_KEYS, how="inner", maintain_order="left")
    if not len(rows) == len(table) == len(ordered.unique(_KEYS)):
        raise ValueError(f"{name}: expected {len(rows)} rows, one for each record and channel of {store.dataset}")
    path = _path(store, name)
    with replacing(path) as output:
        made_from = {"signal_version": signal_version(), **source, "store": store.sha256}
        ordered.write_parquet(output, metadata=made_from)
    return _read(path)


def write_levels(store: Store) -> Features:
    """The smallest table that gives a history: the RMS of each record and channel, and no other column."""
    rows: list[tuple[str, int, str, float]] = []
    for at, (bearing, index) in enumerate(store.table.select("bearing", "index").iter_rows()):
        signal = store.signal(at)
        rows += [(bearing, index, *pair) for pair in zip(signal.channels, rms(signal).tolist(), strict=True)]
    return write_features(store, "levels", pl.DataFrame(rows, schema=[*_KEYS, "rms"], orient="row"), {})


def read_features(store: Store, name: str) -> Features:
    """Fails if the table was made from other files or with another `signal_version`."""
    path = _path(store, name)
    if not path.is_file():
        raise UserError(f"{store.dataset} has no table '{name}': {path} does not exist")
    made_from = pl.read_parquet_metadata(path)
    if made_from.get("store") != store.sha256:
        raise UserError(f"{path} was made from other files of {store.dataset}")
    if made_from.get("signal_version") != signal_version():
        raise UserError(f"{path} was made with another definition of the signal")
    return _read(path)


def _path(store: Store, name: str) -> Path:
    return store.folder / "features" / f"{name}.parquet"


def _read(path: Path) -> Features:
    table = pl.read_parquet(path)
    names = tuple(name for name in table.columns if name not in {*_KEYS, "rms"})
    return Features(table, names, sha256_of(path))
