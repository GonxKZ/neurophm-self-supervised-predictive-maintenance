"""What the GRU and the LSTM share: they read the sequence frame by frame and remember."""

from torch import Tensor, nn

from neurophm.config import Strict
from neurophm.networks._parts import Averaged, Size, Width, divides


class Params(Strict):
    frame: Size = 32  # samples, or steps of a trend, that enter at once
    width: Width = 128  # of the vector; the memory has twice as many units
    depth: Size = 2


class _Memory(nn.Module):
    """[batch, units, frames]: what the cells remember after each frame."""

    def __init__(self, cells: nn.GRU | nn.LSTM, frame: int) -> None:
        super().__init__()
        self.cells, self.frame = cells, frame

    def forward(self, x: Tensor) -> Tensor:
        frames = x.unfold(2, self.frame, self.frame).transpose(1, 2).flatten(2)
        states: Tensor = self.cells(frames)[0]
        return states.transpose(1, 2)


def build(cells: type[nn.GRU | nn.LSTM], params: Params, inputs: int, length: int) -> Averaged:
    divides("frame", params.frame, length)
    units = 2 * params.width
    memory = _Memory(cells(inputs * params.frame, units, params.depth, batch_first=True), params.frame)
    return Averaged([memory], units, inputs, length, params.width)
