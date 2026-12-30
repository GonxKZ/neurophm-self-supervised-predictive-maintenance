"""Every network learns on a processor, in seconds, to tell strikes at two frequencies apart."""

import math

import pytest
import torch
from pydantic import JsonValue
from torch import Tensor, nn
from torch.nn import functional as F

from neurophm.components import create
from neurophm.config import Choice
from neurophm.contracts.nn import Encoder

LENGTH = 512  # 0.08 s at 6.4 kHz
APART = (59, 37)  # samples between two strikes: 108 and 173 Hz, as the two races of a bearing could give
SMALL: dict[str, dict[str, JsonValue]] = {
    "cnn1d": {"channels": [16, 32, 32], "first": {"kernel": 15, "stride": 4}},
    "gru": {"frame": 8, "depth": 1},
    "lstm": {"frame": 8, "depth": 1},
    "patch_transformer": {"patch": 16, "depth": 2},
    "resnet1d": {"channels": [16, 32], "blocks": 1},
    "tcn": {"channels": 32, "levels": 4},
}


def strikes(size: int, generator: torch.Generator) -> tuple[Tensor, Tensor]:
    """[size, 1, LENGTH] and [size]: windows with a strike every so often, and which of the two rhythms each one has.

    Each strike rings and fades. The first one comes at any moment, and each window has its own noise and is divided
    by its RMS, so neither its level nor the height of its peaks says the rhythm.
    """
    rhythm = torch.randint(0, 2, (size,), generator=generator)
    apart = torch.tensor(APART)[rhythm][:, None]
    since = (torch.arange(LENGTH) + apart * torch.rand(size, 1, generator=generator)) % apart
    noise = 0.05 + 0.25 * torch.rand(size, 1, generator=generator)
    x = torch.exp(-since / 4) * torch.sin(math.pi * since / 3) + noise * torch.randn(size, LENGTH, generator=generator)
    return (x / x.square().mean(1, keepdim=True).sqrt())[:, None], rhythm


@pytest.mark.parametrize("name", SMALL)
def test_it_tells_two_rhythms_apart(name: str) -> None:
    torch.manual_seed(0)
    choice = Choice(name=name, params={"width": 32} | SMALL[name])
    encoder = create("networks", choice, Encoder, inputs=1, length=LENGTH)
    model = nn.Sequential(encoder, nn.Linear(encoder.width, 2))
    generator = torch.Generator().manual_seed(0)
    optimiser = torch.optim.AdamW(model.parameters(), 3e-3)
    for _ in range(150):
        x, rhythm = strikes(64, generator)
        optimiser.zero_grad()
        F.cross_entropy(model(x), rhythm).backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1)
        optimiser.step()
    x, rhythm = strikes(512, generator)
    assert (model.eval()(x).argmax(1) == rhythm).float().mean() > 0.9
