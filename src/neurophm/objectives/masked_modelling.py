"""Masked modelling: the encoder sees the whole sequence with some runs of patches replaced (arXiv:2010.02803)."""

from typing import Annotated, Self

import torch
from pydantic import Field, model_validator
from torch import Tensor, nn

from neurophm.config import Strict, UserError
from neurophm.contracts.nn import Batch, Encoder, Objective, TokenEncoder


class Params(Strict):
    hidden: Annotated[float, Field(gt=0, lt=1)] = 0.15  # share of the patches
    span: Annotated[float, Field(ge=1)] = 3.0  # mean number of patches that are hidden in a row

    @model_validator(mode="after")
    def _possible(self) -> Self:
        shortest = 1 / (1 - self.hidden)  # with each patch hidden on its own
        if self.span < shortest:
            raise ValueError(f"hiding {self.hidden} of the patches leaves spans of at least {shortest:.3g} of them")
        return self


def spans(rows: int, tokens: int, params: Params, generator: torch.Generator) -> Tensor:
    """[rows, tokens] True where a patch is hidden: a chain of two states, so that both runs have geometric lengths.

    Each draw either fixes the state of its patch or keeps that of the one before. The state is then the one that the
    last fixing draw left, and the chain needs neither a loop nor to read any value.
    """
    device = generator.device
    end = 1 / params.span
    start = end * params.hidden / (1 - params.hidden)
    hides = torch.full((tokens,), start, device=device)
    shows = torch.full((tokens,), 1 - end, device=device)
    hides[0] = shows[0] = params.hidden  # the first patch has no one before it
    draw = torch.rand(rows, tokens, device=device, generator=generator)
    fixing = (draw < hides) | (draw >= shows)
    last = torch.where(fixing, torch.arange(tokens, device=device), 0).cummax(1).values
    return (draw < hides).gather(1, last)


class MaskedModelling(Objective):
    def __init__(self, params: Params, encoder: TokenEncoder) -> None:
        super().__init__()
        self.params = params
        self.encoder, self.tokens = encoder, encoder
        self.wildcard = nn.Parameter(torch.zeros(encoder.width))
        self.leave = nn.Linear(encoder.width, encoder.inputs * encoder.patch)

    def losses(self, batch: Batch, generator: torch.Generator) -> dict[str, Tensor]:
        net = self.tokens
        patches = net.patches(batch.x)
        hidden = spans(len(patches), net.tokens, self.params, generator)
        shown = torch.where(hidden[..., None], self.wildcard, net.embed(patches))
        rebuilt = self.leave(net.encode(shown + net.positions))
        errors = (rebuilt.float() - patches).square().mean(2)
        # With 16 patches a third of the rows hide nothing, so the mean is over the patches of the batch and not by row
        return {"reconstruction": (errors * hidden).sum() / hidden.sum().clamp(min=1)}


def build(params: Params, encoder: Encoder) -> Objective:
    if not isinstance(encoder, TokenEncoder):
        raise UserError("masked modelling needs an encoder that works with patches")
    return MaskedModelling(params, encoder)
