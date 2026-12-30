"""From the original files of a dataset to the common format. None is opened unless all are the published ones."""

import logging
from inspect import getfile
from pathlib import Path

import polars as pl

from neurophm.components import create, resolve
from neurophm.config import Choice, data_folder, fingerprint
from neurophm.contracts.datasets import DatasetSource
from neurophm.datasets import _archives, _store, _trials
from neurophm.datasets._download import check, writing_in
from neurophm.datasets._store import Store, StoreWriter
from neurophm.files import sha256_of
from neurophm.health import clock

_log = logging.getLogger(__name__)


def convert(dataset: Choice, originals: Path | None = None) -> Store:
    """After a cut, the same call does only what is left. The originals are read from where `download` leaves them."""
    choice = resolve("datasets", dataset)
    source = create("datasets", choice, DatasetSource)
    name = source.info.name
    folder = originals or data_folder() / "original" / name
    if source.files():
        _log.info("checking %d original files in %s", len(source.files()), folder)
        check(source.files(), folder)
    writer = StoreWriter(name, made_from=_provenance(choice, source))
    with writing_in(writer.folder):
        source.convert(folder, writer)
        if copies := _copies(writer.table):
            raise ValueError(f"{name} has the same record twice: {copies}")
        return writer.close()


def _provenance(choice: Choice, source: DatasetSource) -> str:
    """The originals, the parameters and the code that reads them: a trial made with others is converted again."""
    code = [getfile(part) for part in (type(source), _archives, _store, _trials, clock)]
    return fingerprint(
        {
            "originals": [file.sha256 for file in source.files()],
            "params": choice.params,
            "code": [sha256_of(Path(path)) for path in code],
        }
    )


def _copies(table: pl.DataFrame) -> str:
    """The first group of records with the same original. In two parts of a split, they would give the answer away."""
    records = table.unique(["trial", "row"], maintain_order=True)
    equal = records.filter(pl.col("sha256").is_duplicated()).filter(pl.col("sha256") == pl.col("sha256").first())
    return ", ".join(f"trial {trial}, record {row}" for trial, row in equal.select("trial", "row").iter_rows())


def summary(store: Store) -> str:
    """A line for each trial, to see at a glance what has come out."""
    trials = store.table.group_by("trial", maintain_order=True).agg(
        pl.col("bearing").n_unique().alias("bearings"),
        pl.col("row").n_unique().alias("records"),
        pl.col("row").filter("valid").n_unique().alias("valid"),
        pl.col("minute").max().alias("minutes"),
    )
    width = max([5, *(len(name) for name in trials["trial"])])
    lines = [f"{'trial':<{width}}  bearings  records  valid    minutes"]
    for trial, bearings, records, valid, minutes in trials.iter_rows():
        lines.append(f"{trial:<{width}}  {bearings:>8}  {records:>7}  {valid:>5}  {minutes:>9.1f}")
    return "\n".join(lines)
