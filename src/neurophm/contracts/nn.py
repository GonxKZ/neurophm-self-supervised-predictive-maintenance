"""Networks, objectives and batches. The same classes serve both levels of the model:

record level   x = [batch, 1, 2560]        one window of vibration divided by its own RMS
trend level    x = [batch, columns, 16]    sixteen consecutive steps of one bearing

A training step is recorded once as a CUDA graph and then replayed, because on a busy machine launching it from
Python takes most of the time. That puts one condition on samplers and objectives: they never read the value of a
tensor (`item`, `int(t)`, boolean masks, `bincount`), and all their randomness comes from the generator they receive.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum
from typing import ClassVar, Protocol, runtime_checkable

import torch
from torch import Tensor, nn


class Encoder(nn.Module, ABC):
    """Turns a sequence [batch, inputs, length] into one vector [batch, width]."""

    inputs: int
    length: int
    width: int

    @abstractmethod
    def forward(self, x: Tensor) -> Tensor: ...


class TokenEncoder(Encoder):
    """An encoder that cuts the sequence into patches and can work with only some of them.

    `patches`, `embed` and `encode` are separate because masked modelling hides embedded tokens,
    while the masked autoencoder never shows the hidden ones to the encoder.
    """

    patch: int
    positions: nn.Parameter  # [tokens, width]

    @property
    def tokens(self) -> int:
        return self.length // self.patch

    def patches(self, x: Tensor) -> Tensor:
        """[batch, tokens, inputs * patch]: the raw values behind each token."""
        return x.unfold(2, self.patch, self.patch).transpose(1, 2).flatten(2)

    @abstractmethod
    def embed(self, patches: Tensor) -> Tensor:
        """[batch, tokens, width], without positions."""

    @abstractmethod
    def encode(self, tokens: Tensor) -> Tensor:
        """Mixes the tokens it receives, which already carry their position. Any number of them is valid."""

    def forward(self, x: Tensor) -> Tensor:
        return self.encode(self.embed(self.patches(x)) + self.positions).mean(1)


class Pairing(StrEnum):
    """Which partner `y` an objective needs for each `x`. The sampler builds it."""

    NONE = "none"
    SAME_RECORD = "same_record"  # another window or channel of the record; the next record if there is only one window
    SAME_BEARING = "same_bearing"  # as above, and the batch is made of groups of records of the same bearing
    FUTURE = "future"  # y starts `gap` after the end of x, on the same bearing: they never overlap


@dataclass(frozen=True, slots=True)
class Batch:
    x: Tensor  # [batch, inputs, length]
    bearing: Tensor  # [batch] from 0 to bearings - 1: chooses negatives and centres representations; never an input
    bearings: int
    y: Tensor | None = None  # partner of x
    gap: Tensor | None = None  # [batch] log2 of the minutes between x and y
    minute: Tensor | None = None  # [batch] running time of x
    target: Tensor | None = None  # [batch] class, or log(1 + minutes left)
    known: Tensor | None = None  # [batch] False: hidden label, or a trajectory cut before it failed


def required(value: Tensor | None, name: str) -> Tensor:
    if value is None:
        raise ValueError(f"the sampler did not provide '{name}'")
    return value


@runtime_checkable
class Sampler(Protocol):
    def batch(self, size: int, pairing: Pairing, generator: torch.Generator) -> Batch: ...


class Objective(nn.Module, ABC):
    """A way to train an encoder. It owns the extra heads it needs, which are thrown away afterwards."""

    pairing: ClassVar[Pairing] = Pairing.NONE
    encoder: Encoder

    @abstractmethod
    def losses(self, batch: Batch, generator: torch.Generator) -> dict[str, Tensor]:
        """Terms to add up. Each key is the name the term gets in metrics.jsonl."""

    def after_step(self, progress: Tensor) -> None:
        """Runs after every optimiser step. `progress` goes from 0 to 1. A slow copy of the encoder moves here."""


@runtime_checkable
class Scoring(Protocol):
    """An objective whose error also works as a detector: autoencoder, variational autoencoder, latent forecast."""

    def errors(self, batch: Batch) -> Tensor:
        """[batch]: the error of each row, always the same for the same row."""
        ...
