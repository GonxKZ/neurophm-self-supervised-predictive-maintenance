"""Downloads the original files of a public dataset and checks that they are the published ones."""

import argparse
import json
import logging

from pydantic import JsonValue

from neurophm.components import available, create
from neurophm.config import Choice

HELP = "download the original files of a dataset, or go on with them if they were cut"


def configure(parser: argparse.ArgumentParser) -> None:
    add_dataset(parser)


def add_dataset(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("dataset", choices=[name.replace("_", "-") for name in available("datasets")])
    parser.add_argument(
        "--param",
        type=_param,
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="a parameter of the dataset, such as source=github in femto",
    )


def _param(text: str) -> tuple[str, JsonValue]:
    name, equals, value = text.partition("=")
    if not equals:
        raise argparse.ArgumentTypeError(f"'{text}' is not NAME=VALUE")
    try:
        return name, json.loads(value)
    except ValueError:
        return name, value


def choice_of(args: argparse.Namespace) -> Choice:
    return Choice(name=args.dataset.replace("-", "_"), params=dict(args.param))


def run(args: argparse.Namespace) -> int:
    from neurophm.config import data_folder
    from neurophm.contracts.datasets import DatasetSource
    from neurophm.datasets._download import download

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    source = create("datasets", choice_of(args), DatasetSource)
    info, files = source.info, source.files()
    print(info.title, info.page, sep="\n")
    print(f"licence: {info.licence or 'its authors do not state one'}\ncite: {info.citation}", flush=True)
    if not files:
        print(f"there is nothing to download: `neurophm convert {info.name}` makes it")
        return 0
    folder = data_folder() / "original" / info.name
    download(files, folder)
    print(folder)
    return 0
