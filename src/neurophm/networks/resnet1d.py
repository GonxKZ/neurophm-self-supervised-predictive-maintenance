"""One-dimensional residual network: pairs of short filters whose result is added to what entered them."""

from typing import Annotated

from pydantic import Field
from torch import Tensor, nn
from torch.nn import functional as F

from neurophm.config import Strict
from neurophm.contracts.nn import Encoder
from neurophm.networks._parts import Averaged, Filter, Size, Width, convolution, fits


class Params(Strict):
    channels: Annotated[tuple[Size, ...], Field(min_length=1)] = (20, 40, 80, 160)  # of each stage
    blocks: Size = 2  # in each stage
    first: Filter = Filter(kernel=15, stride=4)
    rest: Filter = Filter(kernel=7, stride=2)  # only the first block of a stage has a stride, and not in the first one
    normalise: bool = True  # not in a trend, where the level is what says how worn the bearing is
    width: Width = 128


class _Block(nn.Module):
    def __init__(self, inputs: int, outputs: int, kernel: int, stride: int, normalise: bool) -> None:
        super().__init__()
        self.first = convolution(inputs, outputs, kernel, stride, normalise=normalise)
        self.second = convolution(outputs, outputs, kernel, normalise=normalise)
        same = inputs == outputs and stride == 1
        self.shortcut = nn.Identity() if same else nn.Conv1d(inputs, outputs, 1, stride)

    def forward(self, x: Tensor) -> Tensor:
        return F.relu(self.shortcut(x) + self.second(F.relu(self.first(x))))


def build(params: Params, inputs: int, length: int) -> Encoder:
    first, rest, normalise = params.first, params.rest, params.normalise
    fits("kernel", first.kernel, length)
    before = params.channels[0]
    layers = [convolution(inputs, before, first.kernel, first.stride, normalise=normalise), nn.ReLU()]
    for stage, channels in enumerate(params.channels):
        for block in range(params.blocks):
            stride = rest.stride if stage and not block else 1
            layers.append(_Block(before, channels, rest.kernel, stride, normalise))
            before = channels
    return Averaged(layers, before, inputs, length, params.width)
