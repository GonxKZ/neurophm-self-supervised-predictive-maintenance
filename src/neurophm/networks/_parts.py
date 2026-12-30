"""What several networks share: the sizes that they admit, their convolutions and how they end."""

from collections.abc import Iterable
from typing import Annotated, Self

from pydantic import Field, model_validator
from torch import Tensor, nn

from neurophm.config import Strict, UserError
from neurophm.contracts.nn import Encoder

type Size = Annotated[int, Field(ge=1)]
type Width = Annotated[int, Field(ge=8)]


def fits(what: str, size: int, length: int) -> None:
    if size > length:
        raise UserError(f"a {what} of {size} does not fit in a sequence of {length}")


def divides(what: str, size: int, length: int) -> None:
    """The remainder would be the end of the sequence, which in a trend is the present."""
    fits(what, size, length)
    if length % size:
        raise UserError(f"a {what} of {size} leaves out the last {length % size} of a sequence of {length}")


class Filter(Strict):
    kernel: Size
    stride: Size  # the length is divided by it

    @model_validator(mode="after")
    def _centred_and_without_gaps(self) -> Self:
        if self.kernel % 2 == 0:
            raise ValueError(f"a kernel of {self.kernel} has no centre: it has to be odd")
        if 2 * self.stride > self.kernel + 1:
            raise ValueError(f"with a kernel of {self.kernel}, a stride of {self.stride} would skip the end")
        return self


def convolution(inputs: int, outputs: int, kernel: int, stride: int = 1, *, normalise: bool) -> nn.Module:
    """It normalises each row with its own mean and variance, over all its channels and positions.

    With those of the batch, the vector of a window would depend on which others go with it.
    """
    filters = nn.Conv1d(inputs, outputs, kernel, stride, kernel // 2)
    return nn.Sequential(filters, nn.GroupNorm(1, outputs)) if normalise else filters


class Averaged(Encoder):
    """Layers that answer [batch, channels, positions]. The vector comes from the mean of the positions."""

    def __init__(self, layers: Iterable[nn.Module], channels: int, inputs: int, length: int, width: int) -> None:
        super().__init__()
        self.inputs, self.length, self.width = inputs, length, width
        self.body = nn.Sequential(*layers)
        self.leave = nn.Linear(channels, width)

    def forward(self, x: Tensor) -> Tensor:
        return self.leave(self.body(x).mean(2))
