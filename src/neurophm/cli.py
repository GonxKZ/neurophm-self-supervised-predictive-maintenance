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
        message, code = str(error), 1
    except ModuleNotFoundError as error:
        if error.name is None or error.name.startswith("neurophm"):
            raise  # a mistake in this package
        message, code = f"{error.name} is not installed; it comes with the extras 'research' and 'cpu' or 'cuda'", 1
    except KeyboardInterrupt:
        message, code = "interrupted", 130  # as the shell reports a program that Ctrl-C stopped
    print(f"neurophm: {message}", file=sys.stderr)  # noqa: T201 - the one place that talks to the user for all
    return code


if __name__ == "__main__":
    sys.exit(main())
