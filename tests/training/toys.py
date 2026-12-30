"""Small networks and batches for the tests of the training loop."""

import math
from collections.abc import Callable, Mapping
from typing import Any

import torch
from pydantic import JsonValue
from torch import Tensor, nn
from torch._ops import OpOverload
from torch.utils._python_dispatch import TorchDispatchMode

from neurophm.components import create
from neurophm.config import Choice
from neurophm.contracts.nn import Batch, Encoder, Objective, Pairing

SMALL = Choice(name="patch_transformer", params={"patch": 8, "width": 16, "depth": 1})


class Waves:
    """A sampler of sine waves with a random phase. All its randomness comes from the generator it receives."""

    def batch(self, size: int, pairing: Pairing, generator: torch.Generator) -> Batch:
        device = generator.device
        phase = 2 * math.pi * torch.rand(size, 1, 1, device=device, generator=generator)
        gap = 6 * torch.rand(size, device=device, generator=generator)
        time = torch.arange(64, device=device)[None, None] / 4
        bearing = torch.arange(size, device=device) % 2
        return Batch(
            x=torch.sin(time + phase),
            bearing=bearing,
            bearings=2,
            y=torch.sin(time + phase + gap[:, None, None]),
            gap=gap,
            minute=torch.arange(size, device=device) // 2 * 5.0,
            target=bearing,
        )


class Forgetful(Encoder):
    """It loses part of what it reads, at random and with the generators that everything in PyTorch shares."""

    def __init__(self) -> None:
        super().__init__()
        self.inputs, self.length, self.width = 1, 64, 16
        self.body = nn.Linear(64, 16)

    def forward(self, x: Tensor) -> Tensor:
        return nn.functional.dropout(self.body(x[:, 0]), 0.5)


class NothingIsRead(TorchDispatchMode):
    """Fails at any operation that has to wait for what a tensor holds.

    A step that is recorded on a GPU cannot wait, and there it would be recorded with the values of that moment.
    """

    def __torch_dispatch__(
        self, func: OpOverload, types: object, args: tuple[Any, ...] = (), kwargs: dict[str, Any] | None = None
    ) -> object:
        name = func.name()
        if name in ("aten::index.Tensor", "aten::index_put_"):  # with a mask, the size depends on its values
            waits = any(at is not None and at.dtype == torch.bool for at in args[1])
        else:
            waits = bool({torch.Tag.data_dependent_output, torch.Tag.dynamic_output_shape}.intersection(func.tags))
        assert not waits, f"{name} waits for the value of a tensor"
        return func(*args, **(kwargs or {}))


def small_encoder() -> Encoder:
    return create("networks", SMALL, Encoder, inputs=1, length=64)


def make_objective(
    name: str,
    seed: int = 0,
    params: Mapping[str, JsonValue] | None = None,
    make_encoder: Callable[[], Encoder] = small_encoder,
) -> Objective:
    """The seed decides the initial weights, so the encoder has to be built here."""
    torch.manual_seed(seed)
    encoder = make_encoder()
    return create("objectives", Choice(name=name, params=dict(params or {})), Objective, encoder=encoder)


def weights(model: nn.Module) -> dict[str, Tensor]:
    return {name: value.detach().clone() for name, value in model.state_dict().items()}


def same(one: Mapping[str, Tensor], other: Mapping[str, Tensor]) -> bool:
    """Whether they are equal down to the last bit."""
    return one.keys() == other.keys() and all(torch.equal(value, other[name]) for name, value in one.items())
