"""Transformer over patches of the sequence. The only network here that can hide part of its input."""

from typing import Annotated, Literal, Self

import torch
from pydantic import Field, model_validator
from torch import Tensor, nn

from neurophm.config import Strict, UserError
from neurophm.contracts.nn import TokenEncoder


class Params(Strict):
    patch: Annotated[int, Field(ge=1)] = 64
    width: Annotated[int, Field(ge=8)] = 128
    depth: Annotated[int, Field(ge=1)] = 4
    heads: Annotated[int, Field(ge=1)] = 4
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
        layer = nn.TransformerEncoderLayer(
            params.width, params.heads, 4 * params.width, 0.0, params.activation, batch_first=True, norm_first=True
        )
        self.body = nn.TransformerEncoder(layer, params.depth, nn.LayerNorm(params.width), enable_nested_tensor=False)

    def embed(self, patches: Tensor) -> Tensor:
        return self.projection(patches)

    def encode(self, tokens: Tensor) -> Tensor:
        return self.body(tokens)


def build(params: Params, inputs: int, length: int) -> TokenEncoder:
    if params.patch > length:
        raise UserError(f"a patch of {params.patch} does not fit in a sequence of {length}")
    return PatchTransformer(params, inputs, length)
