"""How far back the temporal convolutional network sees, measured with the gradient and not with its formula."""

import pytest
import torch
from torch import Tensor

from networks.levels import LEVELS, RECORD, Level
from neurophm.networks._parts import Averaged


def seen(level: Level, frame: int) -> Tensor:
    """[length] Which steps of the sequence change that frame of the last level, before the frames are averaged."""
    torch.manual_seed(0)
    encoder = level.build("tcn")
    assert isinstance(encoder, Averaged)
    x = torch.randn(1, level.inputs, level.length, requires_grad=True)
    channels = encoder.body(x)[0, :, frame]
    (channels * torch.randn(len(channels))).sum().backward()
    assert x.grad is not None
    return (x.grad != 0).any(1)[0]


@pytest.mark.parametrize("level", LEVELS, ids=lambda level: level.name)
def test_the_last_frame_has_seen_the_whole_sequence(level: Level) -> None:
    assert seen(level, -1).all()


def test_no_frame_depends_on_a_later_one() -> None:
    first_hundred = seen(RECORD, 99)
    assert first_hundred[:800].all()  # of 8 samples each
    assert not first_hundred[800:].any()
