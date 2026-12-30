"""Every objective learns something at both levels of the model, with the same code."""

import pytest
import torch

from neurophm.components import create
from neurophm.config import Choice, UserError
from neurophm.contracts.nn import Batch, Encoder, Objective, Scoring


def make_batch(inputs: int, length: int, generator: torch.Generator) -> Batch:
    x = torch.randn(16, inputs, length, generator=generator)
    return Batch(
        x=x,
        bearing=torch.arange(16) % 4,
        bearings=4,
        y=0.7 * x + 0.3 * torch.randn(16, inputs, length, generator=generator),
        gap=torch.rand(16, generator=generator),
    )


@pytest.mark.parametrize(("inputs", "length", "patch"), [(1, 2560, 128), (20, 16, 1)], ids=["record", "trend"])
@pytest.mark.parametrize(
    "objective",
    [
        Choice(name="masked_autoencoder"),
        Choice(name="latent_forecast"),
        Choice(name="latent_forecast", params={"target": "slow_copy"}),
        Choice(name="latent_forecast", params={"centred": True}),
    ],
    ids=["mae", "sigreg", "slow_copy", "centred"],
)
def test_the_loss_goes_down_on_a_fixed_batch(inputs: int, length: int, patch: int, objective: Choice) -> None:
    torch.manual_seed(0)
    generator = torch.Generator().manual_seed(0)
    network = Choice(name="patch_transformer", params={"patch": patch, "width": 16, "depth": 1})
    encoder = create("networks", network, Encoder, inputs=inputs, length=length)
    method = create("objectives", objective, Objective, encoder=encoder)
    optimiser = torch.optim.AdamW([p for p in method.parameters() if p.requires_grad], 3e-3)
    fixed = make_batch(inputs, length, generator)
    history: list[float] = []
    for step in range(10):
        total = torch.stack(list(method.losses(fixed, generator).values())).sum()
        optimiser.zero_grad()
        total.backward()
        optimiser.step()
        method.after_step(torch.tensor(step / 10))
        history.append(total.item())
    assert history[-1] < history[0]
    if isinstance(method, Scoring):
        errors = method.errors(fixed)
        assert errors.shape == (16,)
        assert torch.equal(errors, method.errors(fixed))


def test_the_masked_autoencoder_rejects_an_encoder_without_patches() -> None:
    encoder = create("networks", Choice(name="gru"), Encoder, inputs=1, length=2560)
    with pytest.raises(UserError, match="works with patches"):
        create("objectives", Choice(name="masked_autoencoder"), Objective, encoder=encoder)


@pytest.mark.parametrize(("patch", "hidden"), [(256, 0.01), (256, 0.04), (2560, 0.7)])
def test_the_masked_autoencoder_has_to_hide_something(patch: int, hidden: float) -> None:
    network = Choice(name="patch_transformer", params={"patch": patch, "width": 16, "depth": 1})
    encoder = create("networks", network, Encoder, inputs=1, length=2560)
    choice = Choice(name="masked_autoencoder", params={"hidden": hidden})
    with pytest.raises(UserError, match=f"hiding {hidden} of {2560 // patch} patches leaves nothing to rebuild"):
        create("objectives", choice, Objective, encoder=encoder)


def test_the_slow_copy_only_moves_towards_the_encoder_and_never_by_gradient() -> None:
    torch.manual_seed(0)
    network = Choice(name="patch_transformer", params={"patch": 16, "width": 16, "depth": 1})
    encoder = create("networks", network, Encoder, inputs=1, length=64)
    choice = Choice(name="latent_forecast", params={"target": "slow_copy", "momentum": 0.5})
    method = create("objectives", choice, Objective, encoder=encoder)
    slow = [p for p in method.parameters() if not p.requires_grad]
    before = [p.clone() for p in slow]
    method.after_step(torch.tensor(0.0))
    assert all(torch.equal(a, b) for a, b in zip(slow, before, strict=True)), "the copy starts equal, so it stays"
    with torch.no_grad():
        for p in encoder.parameters():
            p.add_(1.0)
    method.after_step(torch.tensor(0.0))  # at the start it moves by 1 - momentum
    copied = slow[: len(list(encoder.parameters()))]
    for now, old in zip(copied, before, strict=False):
        torch.testing.assert_close(now, old + 0.5)
    method.after_step(torch.tensor(1.0))  # and at the end it stops
    for now, old in zip(copied, before, strict=False):
        torch.testing.assert_close(now, old + 0.5)
