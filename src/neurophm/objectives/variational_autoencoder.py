"""Variational autoencoder: the window comes back from a code drawn around a mean, close to a normal (arXiv:1312.6114).

The equation adds the squares of the whole window to `beta` times the divergence. Here everything is divided by the
number of values of the window, so that the loss has the size of the others at both levels of the model.
"""

from typing import Annotated

import torch
from pydantic import Field
from torch import Tensor, nn

from neurophm.config import Strict
from neurophm.contracts.nn import Batch, Encoder, Objective
from neurophm.objectives._parts import perceptron, row_errors


class Params(Strict):
    code: Annotated[int, Field(ge=1)] = 32
    decoder_width: Annotated[int, Field(ge=8)] = 512
    beta: Annotated[float, Field(ge=0)] = 1.0


def divergence(mean: Tensor, log_variance: Tensor) -> Tensor:
    """[rows] KL(N(mean, variance) || N(0, I)), added over the components."""
    return (mean.square() + log_variance.exp() - 1 - log_variance).sum(1) / 2


class VariationalAutoencoder(Objective):
    def __init__(self, params: Params, encoder: Encoder) -> None:
        super().__init__()
        self.params, self.encoder = params, encoder
        self.values = encoder.inputs * encoder.length
        self.describe = nn.Linear(encoder.width, 2 * params.code)
        self.decoder = perceptron(params.code, params.decoder_width, self.values)

    def losses(self, batch: Batch, generator: torch.Generator) -> dict[str, Tensor]:
        mean, log_variance = self._code(batch.x)
        noise = torch.randn(mean.shape, device=mean.device, generator=generator)
        rebuilt = self.decoder(mean + noise * (log_variance / 2).exp())
        return {
            "reconstruction": row_errors(rebuilt, batch.x).mean(),
            "divergence": self.params.beta * divergence(mean, log_variance).mean() / self.values,
        }

    @torch.no_grad()
    def errors(self, batch: Batch) -> Tensor:
        return row_errors(self.decoder(self._code(batch.x)[0]), batch.x)

    def _code(self, x: Tensor) -> tuple[Tensor, Tensor]:
        mean, log_variance = self.describe(self.encoder(x)).float().chunk(2, dim=1)
        return mean, log_variance


def build(params: Params, encoder: Encoder) -> Objective:
    return VariationalAutoencoder(params, encoder)
