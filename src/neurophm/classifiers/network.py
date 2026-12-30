"""A network with labels: from scratch, or from a pretrained encoder, which then keeps learning whole.

The number of steps is the one of the plan. It is chosen before, with the validation bearings and once for every number
of labels, so that nobody stops a training by looking at more labels than it has.
"""

from pathlib import Path
from typing import Annotated, cast

import numpy as np
import torch
from pydantic import Field, ValidationInfo, field_validator
from torch import Tensor

from neurophm.components import Of, create
from neurophm.config import Choice, Strict, UserError
from neurophm.contracts.arrays import Double, Index, Single
from neurophm.contracts.faults import Classifier, ClassifierEstimator, Records, check_disjoint
from neurophm.contracts.nn import Batch, Encoder, Pairing, Sampler
from neurophm.objectives.supervised import Supervised
from neurophm.objectives.virtual_adversarial import Adversary, VirtualAdversarial
from neurophm.training.checkpoints import load_encoder
from neurophm.training.step import Plan, Trainer, best_device

_TOGETHER = 512  # rows that are answered at once


class Params(Strict):
    encoder: Path | None = None  # folder of a pretrained one, with its network
    network: Annotated[Choice | None, Of("networks"), Field(validate_default=True)] = None  # that of one from scratch
    unseen: tuple[str, ...] = ()  # the bearings that will be scored: the encoder must not have seen them
    adversary: Adversary | None = None  # with it (VAT), the rows without a label also teach
    plan: Plan = Plan(steps=400, batch=64)

    @field_validator("network")
    @classmethod
    def _one_network(cls, network: Choice | None, info: ValidationInfo) -> Choice | None:
        """The default is written down here, so that run.json never names a network that was not used."""
        if info.data.get("encoder") is None:
            return network or Choice(name="patch_transformer")
        if network is not None:
            raise ValueError("an encoder already has its network, so it cannot be given another one")
        return None


class _LabelledSampler:
    """Every class weighs the same, and so does every bearing of a class, however many rows it has.

    With `unlabelled`, half of each batch comes from all the bearings, also with the same weight, and without labels.
    """

    def __init__(self, records: Records, device: str, *, unlabelled: bool) -> None:
        names, bearing = np.unique(records.bearings, return_inverse=True)
        labelled = np.flatnonzero(records.targets >= 0)
        target = records.targets[labelled]
        pair = target * len(names) + bearing[labelled]  # a class in a bearing, which may have been healthy before
        bearings = np.bincount(np.unique(pair) // len(names))  # of each class
        weights = np.zeros(len(bearing))
        weights[labelled] = _shares(pair) / bearings[target]
        self._x = torch.from_numpy(_sequences(records.inputs)).to(device)
        self._target = torch.from_numpy(records.targets.astype(np.int64)).to(device)
        self._bearing, self._bearings = torch.from_numpy(bearing).to(device), len(names)
        self._labelled = _cumulative(weights, device)
        self._any = _cumulative(_shares(bearing), device) if unlabelled else None

    def batch(self, size: int, pairing: Pairing, generator: torch.Generator) -> Batch:
        draw = torch.rand(size, device=self._x.device, generator=generator).double()
        rows = torch.searchsorted(self._labelled, draw, right=True)
        known = torch.ones_like(rows, dtype=torch.bool)
        if self._any is not None:
            known = torch.arange(size, device=rows.device) >= size // 2
            rows = torch.where(known, rows, torch.searchsorted(self._any, draw, right=True))
        return Batch(self._x[rows], self._bearing[rows], self._bearings, target=self._target[rows], known=known)


def labelled_sampler(records: Records, device: str, *, unlabelled: bool) -> Sampler:
    return _LabelledSampler(records, device, unlabelled=unlabelled)


class NetworkClassifier:
    def __init__(self, model: Supervised) -> None:
        self.model = model.eval()

    @torch.no_grad()
    def probabilities(self, inputs: Single) -> Double:
        device = next(self.model.parameters()).device
        rows = torch.split(torch.from_numpy(_sequences(inputs)), _TOGETHER)
        return torch.cat([self.model.answers(x.to(device)).double().softmax(1).cpu() for x in rows]).numpy()


class NetworkEstimator:
    def __init__(self, params: Params) -> None:
        self.params = params

    def fit(self, train: Records, validation: Records, seed: int) -> Classifier:
        check_disjoint(*(np.unique(side.bearings).tolist() for side in (train, validation)))
        broken = int((~np.isfinite(train.inputs)).any(axis=tuple(range(1, train.inputs.ndim))).sum())
        if broken:
            raise ValueError(f"{broken} rows have values that are not numbers")
        if (train.targets < 0).all():
            raise UserError("there is no labelled row to learn from")
        torch.manual_seed(seed)  # for the initial weights
        encoder = self._encoder(train.inputs, np.unique(validation.bearings).tolist())
        settings, classes, device = self.params.adversary, len(train.classes), best_device()
        model = Supervised(classes, encoder) if settings is None else VirtualAdversarial(settings, classes, encoder)
        sampler = labelled_sampler(train, device, unlabelled=settings is not None)
        generator = torch.Generator(device).manual_seed(seed)
        Trainer(model.to(device), sampler, self.params.plan, generator).advance(self.params.plan.steps)
        return NetworkClassifier(model)

    def _encoder(self, rows: Single, validation: list[str]) -> Encoder:
        folder, (_, inputs, length) = self.params.encoder, _sequences(rows).shape
        if folder is None:
            return create("networks", cast("Choice", self.params.network), Encoder, inputs=inputs, length=length)
        encoder = load_encoder(folder, unseen=[*self.params.unseen, *validation])
        if (encoder.inputs, encoder.length) != (inputs, length):
            read = [encoder.inputs, encoder.length]
            raise UserError(f"the encoder of {folder} reads {read} and the rows are {[inputs, length]}")
        return encoder.train()


def _sequences(inputs: Single) -> Single:
    """[rows, inputs, length]. A row that is one sequence, such as a window of vibration, has a single input."""
    return inputs[:, None] if inputs.ndim == 2 else inputs


def _shares(group: Index) -> Double:
    """[rows] One over the number of rows of the same group."""
    _, position, count = np.unique(group, return_inverse=True, return_counts=True)
    return 1 / count[position]


def _cumulative(weights: Double, device: str) -> Tensor:
    """Where each row ends in a line of length one, to find the row of a number drawn between zero and one."""
    total = np.cumsum(weights)
    return torch.from_numpy(total / total[-1]).to(device)


def build(params: Params) -> ClassifierEstimator:
    return NetworkEstimator(params)
