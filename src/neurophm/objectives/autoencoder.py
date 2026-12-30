"""Autoencoder: the whole window has to come back from the vector of the encoder. Its error also works as a detector."""

from typing import Annotated

import torch
from pydantic import Field
from torch import Tensor

from neurophm.config import Strict
from neurophm.contracts.nn import Batch, Encoder, Objective
from neurophm.objectives._parts import perceptron, row_errors


class Params(Strict):
    decoder_width: Annotated[int, Field(ge=8)] = 512


class Autoencoder(Objective):
    def __init__(self, params: Params, encoder: Encoder) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = perceptron(encoder.width, params.decoder_width, encoder.inputs * encoder.length)

    def losses(self, batch: Batch, generator: torch.Generator) -> dict[str, Tensor]:
        return {"reconstruction": self._errors(batch.x).mean()}

    @torch.no_grad()
    def errors(self, batch: Batch) -> Tensor:
        return self._errors(batch.x)

    def _errors(self, x: Tensor) -> Tensor:
        return row_errors(self.decoder(self.encoder(x)), x)


def build(params: Params, encoder: Encoder) -> Objective:
    return Autoencoder(params, encoder)
