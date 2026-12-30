"""GRU over frames of the sequence."""

from typing import Annotated

from pydantic import Field
from torch import Tensor, nn

from neurophm.config import Strict, UserError
from neurophm.contracts.nn import Encoder


class Params(Strict):
    frame: Annotated[int, Field(ge=1)] = 32
    width: Annotated[int, Field(ge=8)] = 128
    depth: Annotated[int, Field(ge=1)] = 2


class Gru(Encoder):
    def __init__(self, params: Params, inputs: int, length: int) -> None:
        super().__init__()
        self.inputs, self.length, self.width, self.frame = inputs, length, params.width, params.frame
        self.cells = nn.GRU(inputs * params.frame, params.width, params.depth, batch_first=True)

    def forward(self, x: Tensor) -> Tensor:
        frames = x.unfold(2, self.frame, self.frame).transpose(1, 2).flatten(2)
        states: Tensor = self.cells(frames)[0]
        return states[:, -1]


def build(params: Params, inputs: int, length: int) -> Encoder:
    if params.frame > length:
        raise UserError(f"a frame of {params.frame} does not fit in a sequence of {length}")
    return Gru(params, inputs, length)
