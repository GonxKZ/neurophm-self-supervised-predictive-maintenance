"""Writes the tables of README.md and docs/ again, from the measures that results/ has."""

import argparse
from pathlib import Path

HELP = "write the tables of the pages again, from the measures in results/"


def configure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--check", action="store_true", help="write nothing, and fail if a page is not up to date")


def run(args: argparse.Namespace) -> int:
    from neurophm.evaluation.tables import stale_pages
    from neurophm.files import replacing

    stale = stale_pages(Path())
    for page, text in stale.items():
        if args.check:
            print(f"{page}: its tables are not the ones that results/ gives; run `neurophm report`")
            continue
        with replacing(page) as file:
            file.write(text.encode())
        print(f"{page}: written")
    if not stale:
        print("every table is up to date")
    return 1 if args.check and stale else 0
