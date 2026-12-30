"""One-dimensional convolutional network: a wide filter first, and then short ones that halve the sequence."""

from itertools import pairwise
from typing import Annotated

from pydantic import Field
from torch import nn

from neurophm.config import Strict
from neurophm.contracts.nn import Encoder
from neurophm.networks._parts import Averaged, Filter, Size, Width, convolution, fits


class Params(Strict):
    channels: Annotated[tuple[Size, ...], Field(min_length=1)] = (48, 96, 192, 192, 192)  # of each layer
    first: Filter = Filter(kernel=65, stride=8)
    rest: Filter = Filter(kernel=7, stride=2)
    normalise: bool = True  # not in a trend, where the level is what says how worn the bearing is
    width: Width = 128


def build(params: Params, inputs: int, length: int) -> Encoder:
    first, rest, normalise = params.first, params.rest, params.normalise
    fits("kernel", first.kernel, length)
    layers = [convolution(inputs, params.channels[0], first.kernel, first.stride, normalise=normalise), nn.ReLU()]
    for before, after in pairwise(params.channels):
        layers += [convolution(before, after, rest.kernel, rest.stride, normalise=normalise), nn.ReLU()]
    return Averaged(layers, params.channels[-1], inputs, length, params.width)
