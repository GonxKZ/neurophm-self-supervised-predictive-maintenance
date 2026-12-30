"""Lists the runs and their state. The ones whose process died are marked as interrupted."""

import argparse
from datetime import timedelta

HELP = "list the runs and their state"


def configure(parser: argparse.ArgumentParser) -> None:
    """It needs nothing: NEUROPHM_RUNS says where the runs are."""


def run(args: argparse.Namespace) -> int:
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
