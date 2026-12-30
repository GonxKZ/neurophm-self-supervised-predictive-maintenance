"""Lists the networks, objectives and models that can be named in a configuration file."""

import argparse
from typing import get_args

from neurophm.components import Kind, available

HELP = "list the components that a configuration file can name"


def configure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("kind", choices=get_args(Kind.__value__))


def run(args: argparse.Namespace) -> int:
    print("\n".join(available(args.kind)))
    return 0
