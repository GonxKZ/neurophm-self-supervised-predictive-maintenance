"""Control: say how long passed between two records of a bearing, in octaves of minutes (after arXiv:2108.08721).

It costs little, and it tells whether learning to measure time is already enough.
"""

from typing import Annotated, ClassVar

import torch
from pydantic import Field
from torch import Tensor
from torch.nn import functional as F

from neurophm.config import Strict
from neurophm.contracts.nn import Batch, Encoder, Objective, Pairing, required
from neurophm.objectives._parts import perceptron


class Params(Strict):
    hidden: Annotated[int, Field(ge=8)] = 256


class TimeGap(Objective):
    pairing: ClassVar[Pairing] = Pairing.FUTURE

    def __init__(self, params: Params, encoder: Encoder) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = perceptron(2 * encoder.width, params.hidden, 1)

    def losses(self, batch: Batch, generator: torch.Generator) -> dict[str, Tensor]:
        both = torch.cat([self.encoder(batch.x), self.encoder(required(batch.y, "y"))], 1)
        return {"gap": F.mse_loss(self.head(both)[:, 0].float(), required(batch.gap, "gap"))}


def build(params: Params, encoder: Encoder) -> Objective:
    return TimeGap(params, encoder)
