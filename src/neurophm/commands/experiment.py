"""Runs the experiment that a configuration file describes."""

import argparse
import logging
import signal
from pathlib import Path

HELP = "run the experiment of a configuration file, or go on with it if it was cut"

_REPEAT = 75  # EX_TEMPFAIL: the turn is over, and the same order goes on with the run


def configure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("config", type=Path, help="a TOML file, such as configs/demo.toml")


def run(args: argparse.Namespace) -> int:
    from neurophm.components import create, resolve
    from neurophm.config import read_toml
    from neurophm.contracts.runs import Experiment, ExperimentFile
    from neurophm.runs import open_run

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    log = logging.getLogger(__name__)
    file = read_toml(args.config, ExperimentFile)
    file = file.model_copy(update={"experiment": resolve("experiments", file.experiment)})
    experiment = create("experiments", file.experiment, Experiment)
    before = signal.signal(signal.SIGTERM, signal.default_int_handler)  # whoever stops it, the run is closed
    try:
        with open_run(file, ("neurophm", "experiment", str(args.config))) as recorder:
            if recorder.record.code.dirty:  # better before the hours than after them
                log.warning("there are changes that are not in Git, so this run will not be able to back a table")
            experiment.run(recorder)
    finally:
        signal.signal(signal.SIGTERM, before)
    print(recorder.directory)
    if recorder.record.status == "done":
        return 0
    log.info("the turn is over; repeat the same order to go on")
    return _REPEAT
