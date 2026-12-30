"""Computes the indicators of every record of a converted dataset."""

import argparse
import os
import signal
from collections import Counter
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

HELP = "compute the indicators of every record of a dataset, or go on with them if it was cut"

_RECORDS = 16  # in each part: what is lost if it is cut
_TABLE = "indicators"


def configure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("dataset", help="its name, such as synthetic; it has to be converted already")
    parser.add_argument(
        "--processes",
        type=_positive,
        default=min(4, os.cpu_count() or 1),
        help="how many records are computed at the same time (default: %(default)s)",
    )


def run(args: argparse.Namespace) -> int:
    import shutil

    import polars as pl

    from neurophm.config import UserError
    from neurophm.datasets._features import read_features, write_features
    from neurophm.datasets._store import Store
    from neurophm.signal.definition import signal_version

    store = Store(args.dataset)
    records = len(store.table)
    folder = store.folder / "features"
    try:
        there = read_features(store, _TABLE)
    except UserError:  # it does not exist, or it comes from other files or parameters and is of no use any more
        pass
    else:
        print(f"{folder / _TABLE}.parquet already has the {len(there.table)} rows of {store.dataset}")
        return 0

    parts = folder / f"{_TABLE}.parts"
    made_from = {"signal_version": signal_version(), "store": store.sha256}
    paths = {first: parts / f"{first:06d}.parquet" for first in range(0, records, _RECORDS)}
    for path in filter(Path.is_file, paths.values()):
        found = pl.read_parquet_metadata(path)
        if any(found.get(key) != value for key, value in made_from.items()):
            what = "with another definition of the signal, or from other files"
            raise UserError(f"{path} was computed {what}, and the two are not mixed: delete {parts} to start again")
    missing = [first for first, path in paths.items() if not path.is_file()]
    already = f"{len(paths) - len(missing)} of {len(paths)} parts already computed"
    print(f"{store.dataset}: {records} records, {already}", flush=True)
    for done, _ in enumerate(_compute_all(store.dataset, store.folder.parent, missing, args.processes), start=1):
        if done * 10 // len(missing) > (done - 1) * 10 // len(missing):
            print(f"  {done} of {len(missing)} parts", flush=True)

    table = pl.concat([pl.read_parquet(path) for path in paths.values()])
    issues = Counter(table.unique(["bearing", "index"])["issues"].explode().drop_nulls().to_list())
    features = write_features(store, _TABLE, table.drop("issues"), {})
    shutil.rmtree(parts)
    print(f"{folder / _TABLE}.parquet: {len(features.table)} rows and {len(features.names)} indicators besides the RMS")
    for issue, count in issues.most_common():
        print(f"  {count} records with the warning '{issue}'")
    return 0


def _positive(text: str) -> int:
    if (value := int(text)) < 1:
        raise argparse.ArgumentTypeError("it has to be at least 1")
    return value


def _compute_all(dataset: str, data: Path, parts: Sequence[int], processes: int) -> Iterator[None]:
    """Computes the parts that start at those records, and says so after each one."""
    from concurrent.futures import ProcessPoolExecutor
    from functools import partial
    from multiprocessing import get_context

    compute = partial(compute_part, dataset, data)
    if processes == 1 or len(parts) < 2:
        yield from map(compute, parts)
        return
    before = signal.signal(signal.SIGTERM, signal.default_int_handler)  # so that the other processes also end
    try:
        # A copy of this process would also copy the locks of the threads of polars
        with ProcessPoolExecutor(processes, get_context("spawn")) as pool:
            try:
                with _ctrl_c_waits():
                    done = pool.map(compute, parts)  # the other processes start here
                yield from done
            except KeyboardInterrupt:
                print("finishing the parts that have begun", flush=True)
                pool.shutdown(cancel_futures=True)
                raise
    finally:
        signal.signal(signal.SIGTERM, before)


@contextmanager
def _ctrl_c_waits() -> Iterator[None]:
    """It arrives when this ends, and never to the processes that start meanwhile, which finish what they have begun."""
    signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT})
    try:
        yield
    finally:
        signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGINT})


def compute_part(dataset: str, data: Path, first: int) -> None:
    """Writes the indicators of some records in a row and what the checks say about each one."""
    import numpy as np
    import polars as pl

    from neurophm.contracts.arrays import Double
    from neurophm.datasets._store import Store
    from neurophm.files import replacing
    from neurophm.signal.definition import signal_version
    from neurophm.signal.indicators import indicators
    from neurophm.signal.quality import check

    store = Store(dataset, data)
    rows: list[tuple[str, int, str, list[str]]] = []
    values: list[Double] = []
    names: tuple[str, ...] = ()
    for at in range(first, min(first + _RECORDS, len(store.table))):
        bearing, index = store.table.select("bearing", "index").row(at)
        record = store.signal(at)
        found = indicators(record, store.geometry(bearing), entropy=True)
        names = found.names
        values.append(found.values)
        issues: list[str] = list(check(record).issues)
        rows += [(bearing, index, channel, issues) for channel in record.channels]
    keys = {"bearing": pl.String, "index": pl.Int64, "channel": pl.String, "issues": pl.List(pl.String)}
    table = pl.DataFrame(rows, schema=keys, orient="row").hstack(pl.DataFrame(np.concatenate(values), schema=names))
    with replacing(store.folder / "features" / f"{_TABLE}.parts" / f"{first:06d}.parquet") as output:
        table.write_parquet(output, metadata={"signal_version": signal_version(), "store": store.sha256})
