"""GRU over frames of the sequence: a memory with two gates."""

from torch import nn

from neurophm.contracts.nn import Encoder
from neurophm.networks import _recurrent
from neurophm.networks._recurrent import Params


def build(params: Params, inputs: int, length: int) -> Encoder:
    return _recurrent.build(nn.GRU, params, inputs, length)
