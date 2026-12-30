"""Learning a class from the rows whose label is known."""

from typing import Annotated

import torch
from pydantic import Field
from torch import Tensor, nn
from torch.nn import functional as F

from neurophm.config import Strict
from neurophm.contracts.nn import Batch, Encoder, Objective, required


class Params(Strict):
    classes: Annotated[int, Field(ge=2)] = 2


class Supervised(Objective):
    """Unlike in the other objectives, the head is not thrown away: `answers` is the model."""

    def __init__(self, classes: int, encoder: Encoder) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(encoder.width, classes)

    def answers(self, x: Tensor) -> Tensor:
        """[batch, classes] before the softmax."""
        return self.head(self.encoder(x)).float()

    def losses(self, batch: Batch, generator: torch.Generator) -> dict[str, Tensor]:
        return {"labels": label_loss(self.answers(batch.x), batch)}


def label_loss(answers: Tensor, batch: Batch) -> Tensor:
    """Mean cross-entropy of the rows with a known label; zero if there are none."""
    target = required(batch.target, "target").long()
    known = torch.ones_like(target, dtype=torch.bool) if batch.known is None else batch.known
    total = F.cross_entropy(answers, target.where(known, -1), ignore_index=-1, reduction="sum")
    return total / known.sum().clamp(min=1)


def build(params: Params, encoder: Encoder) -> Objective:
    return Supervised(params.classes, encoder)
