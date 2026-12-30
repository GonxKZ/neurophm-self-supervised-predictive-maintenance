"""Trains a record encoder without labels, and keeps it with the list of the bearings that it has seen.

The bearings are those of `[pretraining]` in protocol/splits.toml, the training side of a fold, or whole datasets
without the ones that will be scored later.
"""

import logging
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Annotated, Self

import torch
from pydantic import model_validator

from neurophm.components import Of, create
from neurophm.config import Choice, Strict, UserError, read_toml
from neurophm.contracts.health import Positive
from neurophm.contracts.nn import Encoder, Objective, Sampler
from neurophm.contracts.runs import Experiment, Recorder
from neurophm.contracts.splits import Bearing, Fold, Splits
from neurophm.datasets._store import Store
from neurophm.evaluation.scores import Tag
from neurophm.signal.definition import WINDOWS
from neurophm.signal.windows import windows
from neurophm.training.checkpoints import save_encoder
from neurophm.training.fit import fit
from neurophm.training.records import record_sampler, split_names
from neurophm.training.step import Plan, best_device

_SPLITS = Path("protocol/splits.toml")  # in the current folder, as the data and the runs
_CHECKS = 8  # batches of the validation bearings that are measured at the end
_log = logging.getLogger(__name__)


class Params(Strict):
    objective: Annotated[Choice, Of("objectives")] = Choice(name="masked_autoencoder")
    network: Annotated[Choice, Of("networks")] = Choice(name="patch_transformer")
    plan: Plan = Plan(steps=5000)
    fold: str | None = None  # "xjtu-life/group-1": the bearings that train in it, instead of those of [pretraining]
    datasets: dict[str, Positive] | None = None  # or everything in these ones, each with its share of the batch...
    without: tuple[Bearing, ...] = ()  # ...but these bearings

    @model_validator(mode="after")
    def _one_source(self) -> Self:
        if self.fold is not None and self.datasets is not None:
            raise ValueError("the bearings come from a fold or from whole datasets, not from both")
        if self.without and self.datasets is None:
            raise ValueError("`without` takes bearings away from `datasets`, and there are none")
        return self


@dataclass(frozen=True, slots=True)
class _Source:
    split: str  # its name in the measures
    train: tuple[str, ...]
    validation: tuple[str, ...]
    kept: tuple[str, ...]  # the bearings that will score or calibrate something, which cannot train
    shares: dict[str, float]


class RecordPretraining:
    def __init__(self, params: Params) -> None:
        self.params = params

    def run(self, recorder: Recorder) -> None:
        left = [seed for seed in recorder.seeds if not recorder.finished(f"seed-{seed}")]
        if not left:
            return
        torch.set_num_threads(1)  # without a GPU, the last digits of the weights depend on how many there are
        source = self._source()
        stores = {name: Store(name) for name in dict.fromkeys([*source.shares, *_datasets(source.validation)])}
        for name, store in stores.items():
            recorder.uses(name, store.sha256)
        seen = _allowed(stores, source)
        count = sum(len(_own(store, source.train)) for store in stores.values())
        _log.info("%s: %d bearings of %s", source.split, count, " and ".join(source.shares))
        device = best_device()
        shares = [(stores[name], share) for name, share in source.shares.items()]
        sampler = record_sampler(shares, source.train, device, windows)
        check = _checking(stores, source.validation, device)
        for seed in left:
            unit = f"seed-{seed}"
            folder = recorder.directory / "encoders" / unit
            torch.manual_seed(seed)  # for the initial weights
            encoder, objective = _networks(self.params)
            log = partial(recorder.log, unit)
            ended = fit(
                objective.to(device),
                sampler,
                self.params.plan,
                seed,
                folder=folder,
                time_is_up=recorder.time_is_up,
                log=log,
            )
            if not ended:
                return
            save_encoder(encoder, self.params.network, seen, folder)
            for path in sorted(folder.iterdir()):
                recorder.artifact(path)
            tag = Tag(self.params.objective.name, seed, source.split)
            measures = [tag.measure("*", "parameters", sum(p.numel() for p in encoder.parameters()))]
            for name, value in _losses(objective, check, self.params.plan.batch).items():
                measures.append(tag.measure("*", name, value))
                _log.info("%s: %s of %.3f on the validation bearings", unit, name, value)
            recorder.measure(unit, measures)

    def _source(self) -> _Source:
        if self.params.datasets is not None:
            return _whole(self.params.datasets, self.params.without)
        splits = read_toml(_SPLITS, Splits)
        if self.params.fold is None:
            chosen = splits.pretraining
            return _Source("pretraining", chosen.train, chosen.validation, chosen.never, dict(chosen.weights))
        fold = _fold(splits, self.params.fold)
        kept = (*fold.validation, *fold.adaptation, *fold.test)
        # Every bearing weighs the same, so each dataset gets as much of the batch as it has bearings
        shares = {name: float(len(_own(Store(name), fold.train))) for name in _datasets(fold.train)}
        return _Source(self.params.fold, fold.train, fold.validation, kept, shares)


def _datasets(bearings: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(name.partition("/")[0] for name in bearings))


def _own(store: Store, names: Iterable[str]) -> list[str]:
    """The bearings of that dataset behind the names of a split, which may be of several."""
    return store.bearings(name for name in names if name.startswith(f"{store.dataset}/"))


def _whole(datasets: dict[str, float], without: Sequence[str]) -> _Source:
    train: list[str] = []
    for name in without:
        if name.partition("/")[0] not in datasets:
            raise UserError(f"{name} cannot be left out of {', '.join(datasets)}: it is not in any of them")
    for store in map(Store, datasets):
        out = _own(store, without)
        train += [name for name in store.table["bearing"].unique(maintain_order=True) if name not in out]
    return _Source("+".join(datasets), tuple(train), (), tuple(without), datasets)


def _fold(splits: Splits, name: str) -> Fold:
    task, _, own = name.rpartition("/")
    for fold in splits.tasks.get(task, ()):
        if fold.name == own:
            return fold
    known = ", ".join(f"{task}/{fold.name}" for task, folds in splits.tasks.items() for fold in folds)
    raise UserError(f"there is no fold '{name}' in {_SPLITS}; there are {known}")


def _allowed(stores: dict[str, Store], source: _Source) -> list[str]:
    """Every name of the bearings that train, once it is known that none of them is one of those that are kept."""
    seen: list[str] = []
    for store in stores.values():
        seen += split_names(store, _own(store, source.train))
    leaked = sorted(set(seen).intersection(source.kept))
    if leaked:
        raise UserError(f"{', '.join(leaked)}: kept to choose, calibrate or score, so an encoder cannot see it")
    return seen


def _checking(stores: dict[str, Store], bearings: Sequence[str], device: str) -> Sampler | None:
    shares = [(stores[name], float(len(_own(stores[name], bearings)))) for name in _datasets(bearings)]
    return record_sampler(shares, bearings, device, windows) if shares else None


@torch.no_grad()
def _losses(objective: Objective, sampler: Sampler | None, size: int) -> dict[str, float]:
    """The mean of each term in the bearings of validation. It says whether it learns, and it chooses nothing."""
    if sampler is None:
        return {}
    generator = torch.Generator(next(objective.parameters()).device).manual_seed(0)  # the same rows for every encoder
    total: defaultdict[str, float] = defaultdict(float)
    for _ in range(_CHECKS):
        for name, value in objective.losses(sampler.batch(size, objective.pairing, generator), generator).items():
            total[name] += value.item() / _CHECKS
    return dict(total)


def _networks(params: Params) -> tuple[Encoder, Objective]:
    encoder = create("networks", params.network, Encoder, inputs=1, length=WINDOWS.length)
    return encoder, create("objectives", params.objective, Objective, encoder=encoder)


def build(params: Params) -> Experiment:
    _networks(params)  # what does not fit together is known before there is a run
    return RecordPretraining(params)
