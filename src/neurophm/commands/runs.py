"""Lists the runs and their state, and publishes the ones that back a table.

The ones whose process died are marked as interrupted.
"""

import argparse
from datetime import timedelta
from pathlib import Path

HELP = "list the runs and their state, or publish one"


def configure(parser: argparse.ArgumentParser) -> None:
    """Without an order it lists them. NEUROPHM_RUNS says where they are."""
    orders = parser.add_subparsers(dest="order", metavar="[order]")
    explained = "copy to results/ the measures that back a table, if the run is finished and anybody could repeat it"
    publish = orders.add_parser("publish", help=explained, description=explained)
    publish.add_argument("id", help="name of the run, such as 20261230-101500-life-baselines")
    publish.add_argument("folder", type=Path, help="results/<topic>")


def run(args: argparse.Namespace) -> int:
    return _publish(args.id, args.folder) if args.order == "publish" else _list()


def _publish(name: str, folder: Path) -> int:
    from neurophm.config import UserError, runs_folder
    from neurophm.evaluation.protocol import Protocol
    from neurophm.runs import publish, read_run

    if folder.resolve().parent != Path("results").resolve():
        raise UserError(f"{folder} is not a folder of results/, which is where the tables look for the runs")
    protocol = Protocol(Path())
    protocol.check()
    protocol.check_run(read_run(runs_folder() / name), topic=folder.name)
    print(publish(runs_folder() / name, folder))
    return 0


def _list() -> int:
    from neurophm.config import runs_folder
    from neurophm.runs import all_runs

    found = all_runs()
    if not found:
        print(f"there are no runs in {runs_folder()}")
        return 0
    width = max(len(directory.name) for directory, _ in found)
    print(f"{'run':<{width}}  {'state':<11}  {'time':>8}  order")
    for directory, record in found:
        if record is None:
            print(f"{directory.name:<{width}}  unreadable")
            continue
        spent = timedelta(seconds=round(record.time.wall_s))
        print(f"{record.id:<{width}}  {record.status:<11}  {spent!s:>8}  {' '.join(record.command[1:])}")
    return 0
