"""The whole path in small and without a GPU: from invented signals to the answer for a bearing that nobody has seen.

It shows that the pieces fit together, and its numbers are not results. The encoder trains for so few steps that it
learns nothing, and the answer does not use it: the remaining life comes from the level of vibration alone.
"""

import hashlib
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import partial
from typing import Annotated, Self

import numpy as np
import polars as pl
import torch
from pydantic import model_validator
from torch import Tensor

from neurophm.components import Of, create
from neurophm.config import Choice, Strict, UserError
from neurophm.contracts.assessment import QualityReport
from neurophm.contracts.bundle import Domain, LifeMember, LifePart, Manifest, Miscoverage, SelfTest
from neurophm.contracts.health import HealthRule, HealthRules, Positive
from neurophm.contracts.life import to_log
from neurophm.contracts.nn import Batch, Encoder, Objective, Pairing
from neurophm.contracts.runs import Experiment, Measure, Recorder
from neurophm.contracts.signals import Signal
from neurophm.contracts.trajectories import Case
from neurophm.datasets import synthetic
from neurophm.datasets._cases import make_cases, make_history
from neurophm.datasets._features import Features, write_levels
from neurophm.datasets._store import Store, StoreWriter
from neurophm.evaluation.scores import Tag, life_scores
from neurophm.life import rms_line
from neurophm.serving.bundle import Example, save_bundle
from neurophm.signal.definition import WINDOWS, signal_version
from neurophm.signal.windows import windows
from neurophm.training.step import Plan, Trainer
from neurophm.uncertainty import margin

_SPLIT = "demo"
_START = datetime(2026, 1, 1, tzinfo=UTC)  # as invented as the bearings
_log = logging.getLogger(__name__)


class Params(Strict):
    data: synthetic.Params = synthetic.Params()
    network: Annotated[Choice, Of("networks")] = Choice(name="patch_transformer")
    objective: Annotated[Choice, Of("objectives")] = Choice(name="masked_autoencoder")
    plan: Plan = Plan(steps=50, batch=32)
    health: HealthRule = HealthRule()
    line: rms_line.Params = rms_line.Params()
    miscoverage: Miscoverage = 0.2
    reaction_minutes: Positive = 30.0
    minutes_after_alarm: Positive = 10.0  # when the new bearing is asked about

    @model_validator(mode="after")
    def _enough(self) -> Self:
        if self.data.bearings < 3:
            raise ValueError("it takes at least three bearings: a new one, and two that calibrate each other")
        return self


@dataclass(frozen=True, slots=True)
class _Bench:
    store: Store
    levels: Features
    known: tuple[str, ...]
    new: str  # nothing learns from it


class Demo:
    def __init__(self, params: Params) -> None:
        self.params = params

    def run(self, recorder: Recorder) -> None:
        bench = self._invent(recorder)
        encoder = self.params.objective.name
        units = {f"{encoder}/seed-{seed}": partial(self._pretrain, seed) for seed in recorder.seeds}
        units["rms_line"] = partial(self._answer, recorder.seeds[0])  # the line has no randomness
        left = [(unit, work) for unit, work in units.items() if not recorder.finished(unit)]
        for at, (unit, work) in enumerate(left):
            if at and recorder.time_is_up():  # each turn does at least one unit
                return
            recorder.measure(unit, work(recorder, unit, bench))

    def _invent(self, recorder: Recorder) -> _Bench:
        """They are always the same, so a run that goes on writes them again."""
        count = self.params.data.bearings
        _log.info("inventing %d bearings that wear out", count)
        writer = StoreWriter("synthetic", recorder.directory / "data")
        synthetic.build(self.params.data).convert(recorder.directory, writer)
        store = writer.close()
        levels = write_levels(store)
        recorder.uses("synthetic", store.sha256)
        recorder.uses("synthetic/levels", levels.sha256)
        *known, new = (f"synthetic/{number}" for number in range(1, count + 1))
        return _Bench(store, levels, tuple(known), new)

    def _pretrain(self, seed: int, recorder: Recorder, unit: str, bench: _Bench) -> list[Measure]:
        params, name = self.params, self.params.objective.name
        torch.manual_seed(seed)  # for the initial weights
        torch.set_num_threads(1)  # the last digits of the measures depend on how many there are
        encoder, objective = _networks(params)
        trainer = Trainer(objective, _windows(bench.store, bench.known), params.plan, _generator(seed))
        for step in range(1, params.plan.steps + 1):
            recorder.log(unit, step, trainer.advance(step))
        with torch.no_grad():
            unseen = objective.losses(_windows(bench.store, [bench.new]).everything(), _generator(seed))
        tag = Tag(name, seed, _SPLIT)
        errors = [tag.measure(bench.new, term, value.item()) for term, value in unseen.items()]
        for error in errors:
            _log.info("%s: %s of %.2f on %s after %d steps", unit, error.metric, error.value, bench.new, trainer.done)
        return [tag.measure("*", "parameters", sum(p.numel() for p in encoder.parameters())), *errors]

    def _answer(self, seed: int, recorder: Recorder, unit: str, bench: _Bench) -> list[Measure]:
        params = self.params
        rules = HealthRules(version=1, default=params.health)
        *known, new = make_cases(bench.store, [*bench.known, bench.new], rules, bench.levels)
        line = rms_line.build(params.line).fit(known, seed)
        members = self._members(known, seed)
        _log.info("%s: learnt from %d bearings, and calibrated with %d", unit, len(known), len(members))
        manifest = Manifest(
            name="demo",
            version="1",
            created_at=datetime.now(UTC),
            licence="MIT",
            trained_on=bench.known,
            signal_version=signal_version(),
            health=params.health,
            domain=Domain(
                least_rate_hz=params.data.rate_hz,
                least_seconds=params.data.seconds,
                speed_hz=(params.data.speed_hz, params.data.speed_hz),
            ),
            life=LifePart(
                point=line.head(),
                members=members,
                miscoverage=params.miscoverage,
                reaction_minutes=params.reaction_minutes,
            ),
            files={},
            self_test=SelfTest(history="history.json", expected="expected.json"),
        )
        example = self._question(bench, new)
        folder = recorder.directory / "model"
        bundle = save_bundle(folder, manifest, example)
        for path in sorted(folder.iterdir()):
            recorder.artifact(path)
        now = example.minutes[-1]
        _log.info("exported to %s, and this is its answer for %s at minute %.0f:", folder, bench.new, now)
        _log.info("%s", example.answer(bundle).model_dump_json(indent=2, exclude={"trend"}, exclude_none=True))
        _log.info("what it could not know: %s lasted another %.2f hours", bench.new, (new.ending.minute - now) / 60)
        return life_scores(Tag("rms_line", seed, _SPLIT), [new], [line.predict(new.trajectory)])

    def _members(self, cases: Sequence[Case], seed: int) -> tuple[LifeMember, ...]:
        """For each bearing, the line learnt without it and by how much it overestimated its life."""
        members: list[LifeMember] = []
        for case in cases:
            line = rms_line.build(self.params.line).fit([other for other in cases if other is not case], seed)
            left = to_log(case.ending.remaining(case.trajectory.minutes))
            excess = margin(line.predict(case.trajectory)[:, 0], left, self.params.reaction_minutes)
            if excess is not None:
                members.append(LifeMember(head=line.head(), margins=(excess,)))
        return tuple(members)

    def _question(self, bench: _Bench, new: Case) -> Example:
        """What was known of the new bearing some minutes after its alarm."""
        path = new.trajectory
        last = path.minutes[-1] if path.alarm is None else path.minutes[path.alarm] + self.params.minutes_after_alarm
        known = (pl.col("bearing") == bench.new) & (pl.col("minute") <= last)
        rows = bench.store.table.with_row_index("at").filter(known)["at"].to_list()
        past = make_history(bench.store, bench.new, bench.levels).until(len(rows))
        lost = bool(np.isnan(past.rms[-1]).any())  # nothing else can go wrong in an invented record
        return Example.of(
            past,
            installation_id=bench.new,
            acquired_at=[_START + timedelta(minutes=minute) for minute in past.minutes.tolist()],
            quality=QualityReport(usable=True, issues=("missing_channel",) if lost else ()),
            signal_sha256=hashlib.sha256(bench.store.signal(rows[-1]).samples.tobytes()).hexdigest(),
        )


@dataclass(frozen=True, slots=True)
class _Windows:
    """The windows of some bearings. As a sampler, any of them is as likely as the others."""

    x: Tensor  # [windows, 1, length]
    bearing: Tensor  # [windows]
    bearings: int

    def everything(self) -> Batch:
        return Batch(self.x, self.bearing, self.bearings)

    def batch(self, size: int, pairing: Pairing, generator: torch.Generator) -> Batch:
        chosen = torch.randint(len(self.x), (size,), generator=generator)
        return Batch(self.x[chosen], self.bearing[chosen], self.bearings)


def _windows(store: Store, bearings: Sequence[str]) -> _Windows:
    x: list[Tensor] = []
    owner: list[int] = []
    for row, bearing in enumerate(store.table["bearing"]):
        if bearing in bearings:
            found = torch.from_numpy(windows(store.signal(row))).reshape(-1, 1, WINDOWS.length)
            x.append(found)
            owner += [bearings.index(bearing)] * len(found)
    return _Windows(torch.cat(x), torch.tensor(owner), len(bearings))


def _generator(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _networks(params: Params) -> tuple[Encoder, Objective]:
    encoder = create("networks", params.network, Encoder, inputs=1, length=WINDOWS.length)
    objective = create("objectives", params.objective, Objective, encoder=encoder)
    if objective.pairing is not Pairing.NONE:
        raise UserError(f"{params.objective.name} needs pairs of windows, and the demonstration does not make them")
    return encoder, objective


def build(params: Params) -> Experiment:
    """Tries the parts together here, so that the ones that do not fit are known before there is a run."""
    _networks(params)
    seconds, rate = params.data.seconds, params.data.rate_hz
    silence = Signal(np.zeros((1, round(seconds * rate)), dtype=np.float32), rate, ("horizontal",), "g")
    if not windows(silence).size:
        least = WINDOWS.length / WINDOWS.rate_hz
        raise UserError(f"a record of {seconds:g} s at {rate:g} Hz does not fill a window of {least:g} s")
    return Demo(params)
