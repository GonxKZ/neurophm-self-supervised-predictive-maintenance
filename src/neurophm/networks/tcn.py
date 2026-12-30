"""Temporal convolutional network: filters that only look back, twice as far in each level (arXiv:1803.01271)."""

from typing import Annotated

from pydantic import Field
from torch import Tensor, nn
from torch.nn import functional as F

from neurophm.config import Strict
from neurophm.contracts.nn import Encoder
from neurophm.networks._parts import Averaged, Size, Width, divides


class Params(Strict):
    frame: Size = 8  # samples, or steps of a trend, that enter at once
    channels: Size = 120
    levels: Size = 6  # the last frame sees 1 + 2 (kernel - 1) (2^levels - 1) frames
    kernel: Annotated[int, Field(ge=2)] = 5
    width: Width = 128


class _Level(nn.Module):
    """Two filters whose values are `apart` frames from each other, added to what entered them."""

    def __init__(self, channels: int, kernel: int, apart: int) -> None:
        super().__init__()
        self.back = (kernel - 1) * apart
        self.first = nn.Conv1d(channels, channels, kernel, dilation=apart)
        self.second = nn.Conv1d(channels, channels, kernel, dilation=apart)

    def forward(self, x: Tensor) -> Tensor:
        h = F.relu(self.first(F.pad(x, (self.back, 0))))
        return x + F.relu(self.second(F.pad(h, (self.back, 0))))


def build(params: Params, inputs: int, length: int) -> Encoder:
    divides("frame", params.frame, length)
    enter = nn.Conv1d(inputs, params.channels, params.frame, params.frame)
    levels = [_Level(params.channels, params.kernel, 2**i) for i in range(params.levels)]
    return Averaged([enter, *levels], params.channels, inputs, length, params.width)
