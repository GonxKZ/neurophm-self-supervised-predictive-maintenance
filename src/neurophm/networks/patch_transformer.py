"""Transformer over patches of the sequence. The only network here that can hide part of its input."""

from typing import Literal, Self

import torch
from pydantic import model_validator
from torch import Tensor, nn

from neurophm.config import Strict
from neurophm.contracts.nn import TokenEncoder
from neurophm.networks._parts import Size, Width, divides


class Params(Strict):
    patch: Size = 64
    width: Width = 128
    depth: Size = 4
    heads: Size = 4
    activation: Literal["gelu", "relu"] = "gelu"

    @model_validator(mode="after")
    def _shared(self) -> Self:
        if self.width % self.heads:
            raise ValueError(f"width is {self.width}, which is not a multiple of its {self.heads} heads")
        return self


class PatchTransformer(TokenEncoder):
    def __init__(self, params: Params, inputs: int, length: int) -> None:
        super().__init__()
        self.inputs, self.length, self.width, self.patch = inputs, length, params.width, params.patch
        self.projection = nn.Linear(inputs * params.patch, params.width)
        self.positions = nn.Parameter(0.02 * torch.randn(self.tokens, params.width))
        # `nn.TransformerEncoder` would copy one layer `depth` times, and all of them would start with the same weights.
        layers = [
            nn.TransformerEncoderLayer(
                params.width, params.heads, 4 * params.width, 0.0, params.activation, batch_first=True, norm_first=True
            )
            for _ in range(params.depth)
        ]
        self.body = nn.Sequential(*layers, nn.LayerNorm(params.width))

    def embed(self, patches: Tensor) -> Tensor:
        return self.projection(patches)

    def encode(self, tokens: Tensor) -> Tensor:
        return self.body(tokens)


def build(params: Params, inputs: int, length: int) -> TokenEncoder:
    divides("patch", params.patch, length)
    return PatchTransformer(params, inputs, length)
