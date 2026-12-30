"""Temporal contrast: within one bearing, the closer in time two records are, the more alike (arXiv:2312.16424).

Every row is only compared with rows of its own bearing. A representation that recognises the bearing and nothing else
cannot tell them apart, so it stays at the loss of chance.
"""

import math
from typing import Annotated, ClassVar

import torch
from pydantic import Field
from torch import Tensor

from neurophm.config import Strict
from neurophm.contracts.nn import Batch, Encoder, Objective, Pairing, required
from neurophm.objectives._parts import perceptron, similarities


class Params(Strict):
    projection: Annotated[int, Field(ge=8)] = 64
    temperature: Annotated[float, Field(gt=0)] = 0.1
    sharpness: Annotated[float, Field(gt=0)] = 0.1  # per minute: at 11 minutes a pair weighs one half


def closeness(minute: Tensor, sharpness: float) -> Tensor:
    """[rows, rows] The soft weights 2 * sigmoid(-sharpness * |t - t'|): one at the same instant, zero far away."""
    return 2 * torch.sigmoid(-sharpness * (minute[:, None] - minute).abs())


def soft_info_nce(similarity: Tensor, weight: Tensor, candidate: Tensor) -> Tensor:
    """InfoNCE where every candidate of a row is its partner as much as its weight says.

    The weights of each row are divided by their sum, so that a bearing seen every ten seconds, with many records close
    to each other, does not count more than another seen every ten minutes.
    """
    logarithm = similarity.masked_fill(~candidate, -math.inf).log_softmax(1).masked_fill(~candidate, 0)
    weight = weight * candidate
    return -((weight * logarithm).sum(1) / weight.sum(1)).mean()


class TemporalContrastive(Objective):
    pairing: ClassVar[Pairing] = Pairing.SAME_BEARING

    def __init__(self, params: Params, encoder: Encoder) -> None:
        super().__init__()
        self.params, self.encoder = params, encoder
        self.project = perceptron(encoder.width, 256, params.projection)

    def losses(self, batch: Batch, generator: torch.Generator) -> dict[str, Tensor]:
        one, other = (self.project(self.encoder(x)) for x in (batch.x, required(batch.y, "y")))
        similarity = similarities(one, other, self.params.temperature)
        weight = closeness(required(batch.minute, "minute"), self.params.sharpness)
        same = batch.bearing[:, None] == batch.bearing
        both = soft_info_nce(similarity, weight, same) + soft_info_nce(similarity.T, weight, same)
        return {"contrast": both / 2}


def build(params: Params, encoder: Encoder) -> Objective:
    return TemporalContrastive(params, encoder)
