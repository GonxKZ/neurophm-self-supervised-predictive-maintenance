"""What a step of each objective costs on the GPU, and whether a training repeats down to the last bit.

    python -m neurophm.training.benchmark

The signals are invented. Repeating the order goes on where it was cut. Each case is a line of `metrics.jsonl`, in the
folder of the run:

ms, launched_ms     of a step that is recorded once and replayed, and of one that Python launches every time
prepare_s           from nothing to the first step that is replayed
mib                 GPU memory of the training, without that of its data
as_launched         recording the step does not change the weights
as_whole            neither does a cut, at a step that is another one in each case
before, after       loss of the same rows before and after the training
load, cpu_*, gpu_*  medians of the machine while `ms` was measured: work that waits for a processor, MHz and watts
"""

import argparse
import gc
import logging
import os
import shutil
import statistics
import subprocess  # nosec B404 # only asks the driver, with fixed arguments
import sys
import tempfile
import time
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
from pathlib import Path
from threading import Event, Thread
from typing import Self

import torch
from torch import Tensor

from neurophm.components import available, create
from neurophm.config import Choice, runs_folder
from neurophm.contracts.nn import Batch, Encoder, Objective, Pairing, Sampler
from neurophm.contracts.runs import ExperimentFile, Recorder
from neurophm.datasets import synthetic
from neurophm.datasets._store import StoreWriter
from neurophm.runs import open_run
from neurophm.signal.definition import WINDOWS
from neurophm.signal.windows import windows
from neurophm.training.checkpoints import load_training, save_training
from neurophm.training.records import record_sampler
from neurophm.training.step import Plan, Trainer

_OBJECTIVES = {name: Choice(name=name) for name in available("objectives")} | {
    "latent_forecast/centred": Choice(name="latent_forecast", params={"centred": True}),
    "latent_forecast/slow_copy": Choice(name="latent_forecast", params={"target": "slow_copy"}),
    "latent_forecast/vicreg": Choice(name="latent_forecast", params={"regulariser": "vicreg"}),
}
_LABELLED = ("supervised", "virtual_adversarial")
_CHECKED = 12  # steps after which the weights of two trainings are compared
_COLUMNS, _ROWS = 69, 16  # what the design of the second level gives to its networks
_log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Case:
    level: str
    name: str
    batch: int
    network: Choice
    inputs: int
    length: int

    @property
    def unit(self) -> str:
        return f"{self.level}/{self.name}/{self.batch}"


def all_cases() -> list[Case]:
    """Every objective at both levels, with 256 rows. The ones with labels also with 64, as when they fine-tune."""
    record = Choice(name="patch_transformer", params={"patch": 64, "width": 128, "depth": 4})
    trend = Choice(name="patch_transformer", params={"patch": 1, "width": 64, "depth": 2})
    return [
        Case(level, name, batch, network, inputs, length)
        for level, network, inputs, length in (("record", record, 1, WINDOWS.length), ("trend", trend, _COLUMNS, _ROWS))
        for name in _OBJECTIVES
        for batch in ((256, 64) if name in _LABELLED else (256,))
    ]


def new_trainer(
    case: Case, sampler: Sampler, plan: Plan, device: str, seed: int = 0, *, record: bool = True
) -> Trainer:
    """The seed only decides the initial weights: what is drawn afterwards is always the same."""
    torch.manual_seed(seed)
    encoder = create("networks", case.network, Encoder, inputs=case.inputs, length=case.length)
    objective = create("objectives", _OBJECTIVES[case.name], Objective, encoder=encoder).to(device)
    return Trainer(objective, sampler, plan, torch.Generator(device).manual_seed(0), record=record)


def measure(case: Case, sampler: Sampler, steps: int, cut: int, device: str) -> dict[str, float]:
    plan = Plan(steps=_CHECKED + steps, batch=case.batch)

    def loss(trainer: Trainer) -> float:
        same = torch.Generator(device).manual_seed(1)
        with torch.no_grad():
            batch = sampler.batch(case.batch, trainer.objective.pairing, same)
            return sum(value.item() for value in trainer.objective.losses(batch, same).values())

    if device == "cuda":
        gc.collect()  # the case before this one gives back its memory
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    data = torch.cuda.memory_reserved()
    start = time.perf_counter()
    trainer = new_trainer(case, sampler, plan, device)
    trainer.advance(Trainer.WARM + 1)
    prepared = time.perf_counter() - start
    trainer.advance(_CHECKED)
    whole = _weights(trainer)
    with _Machine() as machine:
        ms = _timed(trainer, plan.steps)
    memory = (torch.cuda.max_memory_reserved() - data) / 2**20

    launched = new_trainer(case, sampler, plan, device, record=False)
    before = loss(launched)
    launched.advance(Trainer.WARM + 1)
    launched_ms = _timed(launched, _CHECKED)

    with tempfile.TemporaryDirectory(dir=runs_folder()) as folder:
        first, second = (new_trainer(case, sampler, plan, device, seed) for seed in (0, 1))
        first.advance(cut)
        save_training(first, Path(folder) / "training.pt")
        load_training(second, Path(folder) / "training.pt")
    second.advance(_CHECKED)
    return {
        "ms": round(ms, 2),
        "launched_ms": round(launched_ms, 1),
        "prepare_s": round(prepared, 2),
        "mib": round(memory),
        "as_launched": _same(whole, _weights(launched)),
        "as_whole": _same(whole, _weights(second)),
        "cut": cut,
        "before": before,
        "after": loss(trainer),
        **machine.medians(),
    }


def _timed(trainer: Trainer, until: int) -> float:
    """Milliseconds of each step from where it is to `until`."""
    start, done = time.perf_counter(), trainer.done
    trainer.advance(until)  # it reads the last losses, so the GPU has ended when it returns
    return 1e3 * (time.perf_counter() - start) / (until - done)


def _weights(trainer: Trainer) -> dict[str, Tensor]:
    return {name: value.clone() for name, value in trainer.objective.state_dict().items()}


def _same(one: dict[str, Tensor], other: dict[str, Tensor]) -> bool:
    return all(torch.equal(value, other[name]) for name, value in one.items())


class Trends:
    """Invented rows of twelve bearings, one a minute, whose columns wander."""

    _BEARINGS, _MINUTES, _LONGEST = 12, 600, 64

    def __init__(self, device: str) -> None:
        generator = torch.Generator(device).manual_seed(0)
        steps = torch.randn(self._BEARINGS, self._MINUTES, _COLUMNS, device=device, generator=generator)
        self.rows = steps.cumsum(1) / 10

    def batch(self, size: int, pairing: Pairing, generator: torch.Generator) -> Batch:
        draw = torch.rand(3, size, device=self.rows.device, generator=generator)
        bearing = (draw[0] * self._BEARINGS).long()
        if pairing is Pairing.SAME_BEARING:
            bearing = bearing[torch.arange(size, device=bearing.device) // 32]
        gap = (self._LONGEST ** draw[1]).long()
        first = (draw[2] * (self._MINUTES - 2 * _ROWS - self._LONGEST)).long()
        x, y = (self._windows(bearing, start) for start in (first, first + _ROWS - 1 + gap))
        return Batch(x, bearing, self._BEARINGS, y=y, gap=gap.float().log2(), minute=first.float())

    def _windows(self, bearing: Tensor, first: Tensor) -> Tensor:
        """[batch, columns, rows]"""
        return self.rows[bearing[:, None], first[:, None] + torch.arange(_ROWS, device=first.device)].transpose(1, 2)


@dataclass(frozen=True, slots=True)
class _Labelled:
    """The same batches, with an invented class for each row."""

    sampler: Sampler

    def batch(self, size: int, pairing: Pairing, generator: torch.Generator) -> Batch:
        batch = self.sampler.batch(size, pairing, generator)
        return replace(batch, target=batch.bearing % 2)


def make_samplers(bearings: int, folder: Path, device: str) -> dict[str, Sampler]:
    """One for each level, with the data where the networks are."""
    writer = StoreWriter("synthetic", folder)
    synthetic.build(synthetic.Params(bearings=bearings)).convert(folder, writer)
    names = [f"synthetic/{number}" for number in range(1, bearings + 1)]
    records = record_sampler([(writer.close(), 1.0)], names, device, windows)
    return {"record": _Labelled(records), "trend": _Labelled(Trends(device))}


class _Machine:
    """Reads twice a second how busy the machine is and how fast it goes. What it does not say is left out."""

    def __init__(self) -> None:
        self._readings: dict[str, list[float]] = {}
        self._over = Event()
        self._thread = Thread(target=self._watch, daemon=True)

    def __enter__(self) -> Self:
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._over.set()
        self._thread.join()

    def medians(self) -> dict[str, float]:
        return {name: round(statistics.median(values), 1) for name, values in self._readings.items()}

    def _watch(self) -> None:
        while not self._over.is_set():
            for name, value in {"load": os.getloadavg()[0], **_processor(), **_gpu()}.items():
                self._readings.setdefault(name, []).append(value)
            self._over.wait(0.5)


def _processor() -> dict[str, float]:
    """Its watts are those of the whole package. Only AMD processors with graphics say them to anybody."""
    found: dict[str, float] = {}
    clocks = [int(path.read_text()) for path in Path("/sys/devices/system/cpu").glob("cpu*/cpufreq/scaling_cur_freq")]
    if clocks:
        found["cpu_mhz"] = statistics.median(clocks) / 1e3
    for path in Path("/sys/class/hwmon").glob("*/power1_average"):
        if path.with_name("name").read_text().strip() == "amdgpu":
            found["cpu_w"] = int(path.read_text()) / 1e6
    return found


def _gpu() -> dict[str, float]:
    program = shutil.which("nvidia-smi")
    if program is not None:
        order = [program, "--query-gpu=clocks.sm,power.draw", "--format=csv,noheader,nounits", "--id=0"]
        done = subprocess.run(order, capture_output=True, text=True, check=False)  # noqa: S603 # nosec B603
        with suppress(ValueError):  # the driver has failed, or the card does not say it
            clock, power = map(float, done.stdout.split(","))
            return {"gpu_mhz": clock, "gpu_w": power}
    return {}


def run(recorder: Recorder, cases: Sequence[Case], samplers: dict[str, Sampler], steps: int, device: str) -> None:
    left = [(at, case) for at, case in enumerate(cases) if not recorder.finished(case.unit)]
    if left:
        measure(left[0][1], samplers[left[0][1].level], steps=1, cut=1, device=device)  # the first one is always slower
    for number, (at, case) in enumerate(left):
        if number and recorder.time_is_up():  # each turn does at least one case
            return
        found = measure(case, samplers[case.level], steps, cut=1 + 7 * at % (_CHECKED - 1), device=device)
        recorder.log(case.unit, steps, found)
        recorder.measure(case.unit, ())  # a time is not a result, so it only says that it has ended
        _log.info("%s: %s", case.unit, found)


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m neurophm.training.benchmark", description=__doc__)
    parser.formatter_class = argparse.RawDescriptionHelpFormatter
    parser.add_argument("--steps", type=int, default=300, help="steps of each case that are timed")
    parser.add_argument("--minutes", type=float, help="length of a turn; the same order goes on with the next one")
    args = parser.parse_args(arguments)
    if not torch.cuda.is_available():
        parser.error("this process cannot see a GPU, and that is what it measures")
    logging.basicConfig(format="%(message)s")
    _log.setLevel(logging.INFO)
    choice = Choice(name="training_benchmark", params={"steps": args.steps})
    order = ("python", "-m", "neurophm.training.benchmark", "--steps", str(args.steps))
    with open_run(ExperimentFile(experiment=choice, seeds=(0,), minutes=args.minutes), order) as recorder:
        with tempfile.TemporaryDirectory(dir=recorder.directory) as folder:
            samplers = make_samplers(8, Path(folder), "cuda")
        run(recorder, all_cases(), samplers, args.steps, "cuda")
    _log.info("%s: %s", recorder.directory, recorder.record.status)
    return 0 if recorder.record.status == "done" else 75  # as the command `experiment`


if __name__ == "__main__":
    sys.exit(main())
