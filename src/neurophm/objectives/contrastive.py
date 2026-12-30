"""Contrastive learning: two views of one record have to look more alike than those of two records (arXiv:1807.03748).

The views are what the sampler gives: another window or channel, or the next record. Neither is scaled nor cut and
reordered, as in other works: in vibration the first hides how bad the fault is and the second breaks its rhythm.
"""

from typing import Annotated, ClassVar

import torch
from pydantic import Field
from torch import Tensor
from torch.nn import functional as F

from neurophm.config import Strict
from neurophm.contracts.nn import Batch, Encoder, Objective, Pairing, required
from neurophm.objectives._parts import perceptron, similarities


class Params(Strict):
    projection: Annotated[int, Field(ge=8)] = 64
    temperature: Annotated[float, Field(gt=0)] = 0.1


def info_nce(similarity: Tensor) -> Tensor:
    """Mean of -log p, where p is the share that the softmax of each row gives to its partner, on the diagonal."""
    return F.cross_entropy(similarity, torch.arange(len(similarity), device=similarity.device))


class Contrastive(Objective):
    pairing: ClassVar[Pairing] = Pairing.SAME_RECORD

    def __init__(self, params: Params, encoder: Encoder) -> None:
        super().__init__()
        self.params, self.encoder = params, encoder
        self.project = perceptron(encoder.width, 256, params.projection)

    def losses(self, batch: Batch, generator: torch.Generator) -> dict[str, Tensor]:
        one, other = (self.project(self.encoder(x)) for x in (batch.x, required(batch.y, "y")))
        similarity = similarities(one, other, self.params.temperature)
        return {"contrast": (info_nce(similarity) + info_nce(similarity.T)) / 2}


def build(params: Params, encoder: Encoder) -> Objective:
    return Contrastive(params, encoder)
