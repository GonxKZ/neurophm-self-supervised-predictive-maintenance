"""Converts the original files of a dataset to the common format, which is what the rest of the program reads."""

import argparse
import logging
from pathlib import Path

from neurophm.commands.download import add_dataset, choice_of

HELP = "convert the original files of a dataset to the common format, or go on with it if it was cut"


def configure(parser: argparse.ArgumentParser) -> None:
    add_dataset(parser)
    parser.add_argument(
        "--from",
        dest="originals",
        type=Path,
        metavar="FOLDER",
        help="where the originals are, if `neurophm download` did not bring them; they are only read",
    )


def run(args: argparse.Namespace) -> int:
    from neurophm.datasets._conversion import convert, summary

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    store = convert(choice_of(args), args.originals)
    print(summary(store))
    print(store.folder)
    return 0
