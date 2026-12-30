"""The training loop: the learning rate that was planned, and the same numbers however the steps are divided."""

import math

import pytest
import torch
from torch import Tensor

from neurophm.components import create
from neurophm.config import Choice
from neurophm.contracts.nn import Batch, Encoder, Objective, Pairing
from neurophm.training.step import Plan, Trainer


class Waves:
    """A sampler of sine waves with a random phase. All its randomness comes from the generator it receives."""

    def batch(self, size: int, pairing: Pairing, generator: torch.Generator) -> Batch:
        assert pairing is Pairing.NONE
        phase = 2 * math.pi * torch.rand(size, 1, 1, generator=generator)
        x = torch.sin(torch.arange(64)[None, None] / 4 + phase)
        return Batch(x=x, bearing=torch.zeros(size, dtype=torch.long), bearings=1)


def make_trainer(steps: int = 12, seed: int = 0, clip: float = 1.0) -> Trainer:
    torch.manual_seed(seed)
    network = Choice(name="patch_transformer", params={"patch": 8, "width": 16, "depth": 1})
    encoder = create("networks", network, Encoder, inputs=1, length=64)
    objective = create("objectives", Choice(name="masked_autoencoder"), Objective, encoder=encoder)
    plan = Plan(steps=steps, batch=16, rate=1e-2, clip=clip)
    return Trainer(objective, Waves(), plan, torch.Generator().manual_seed(seed))


def weights(trainer: Trainer) -> list[Tensor]:
    return [p.detach().clone() for p in trainer.objective.parameters()]


def test_the_rate_rises_in_a_line_and_falls_in_half_a_cosine() -> None:
    rates = Plan(steps=100, rate=1.0, warmup=0.1, floor=0.01).rates(torch.device("cpu"))
    torch.testing.assert_close(rates[:10], torch.arange(1, 11) / 10)
    assert rates[10].item() == pytest.approx(1.0)
    assert rates[55].item() == pytest.approx(0.505)  # half way down, between 1 and 0.01
    assert rates[-1].item() == pytest.approx(0.01, abs=1e-3)
    assert (rates[10:].diff() < 0).all()


def test_training_does_better_than_always_answering_the_mean() -> None:
    last = make_trainer(steps=60).advance(60)
    assert set(last) == {"reconstruction"}
    assert last["reconstruction"] < 0.45  # the variance of a sine wave, which is what the mean gets, is 0.5


def test_the_gradient_is_cut_to_the_norm_of_the_plan() -> None:
    trainer = make_trainer(clip=1e-3)
    trainer.advance(1)
    gradients = [p.grad for p in trainer.objective.parameters() if p.grad is not None]
    assert torch.nn.utils.get_total_norm(gradients).item() == pytest.approx(1e-3, rel=0.01)


def test_two_turns_give_the_same_weights_as_one() -> None:
    whole, parts = make_trainer(), make_trainer()
    whole.advance(12)
    parts.advance(5)
    parts.advance(12)
    assert all(torch.equal(a, b) for a, b in zip(weights(whole), weights(parts), strict=True))


def test_the_seed_decides_everything() -> None:
    one, same, other = make_trainer(seed=1), make_trainer(seed=1), make_trainer(seed=2)
    values = [trainer.advance(6)["reconstruction"] for trainer in (one, same, other)]
    assert values[0] == values[1] != values[2]
