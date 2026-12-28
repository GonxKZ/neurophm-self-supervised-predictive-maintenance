"""`neurophm <command>`. Each module in `neurophm.commands` is one command."""

import argparse
import sys
from collections.abc import Sequence
from typing import Protocol, cast

from neurophm.components import available, load
from neurophm.config import UserError


class Command(Protocol):
    HELP: str

    def configure(self, parser: argparse.ArgumentParser) -> None: ...
    def run(self, args: argparse.Namespace) -> int:
        """Heavy imports go here: `neurophm --help` must not load PyTorch."""
        ...


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="neurophm", description="Bearing diagnosis and prognosis from vibration.")
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")
    found = {name: cast("Command", load("commands", name)) for name in available("commands")}
    for name, command in found.items():
        command.configure(commands.add_parser(name.replace("_", "-"), help=command.HELP, description=command.HELP))
    args = parser.parse_args(argv)
    try:
        return found[str(args.command).replace("-", "_")].run(args)
    except UserError as error:
        print(f"neurophm: {error}", file=sys.stderr)  # noqa: T201 - the one place that talks to the user for all
        return 1
    except KeyboardInterrupt:
        print("neurophm: interrupted", file=sys.stderr)  # noqa: T201
        return 130  # as the shell reports a program that Ctrl-C stopped


if __name__ == "__main__":
    sys.exit(main())
