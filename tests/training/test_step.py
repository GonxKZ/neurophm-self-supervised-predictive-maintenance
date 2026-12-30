"""The training step: the learning rate that was planned, and the same numbers however the steps are divided."""

import pytest
import torch
from pydantic import ValidationError
from torch import Tensor, nn

from neurophm.contracts.nn import Batch, Objective
from neurophm.training.step import Plan, Trainer
from training.toys import Forgetful, Waves, make_objective, same, weights


def make_trainer(steps: int = 12, seed: int = 0, clip: float = 1.0) -> Trainer:
    objective = make_objective("masked_autoencoder", seed)
    plan = Plan(steps=steps, batch=16, rate=1e-2, clip=clip)
    return Trainer(objective, Waves(), plan, torch.Generator().manual_seed(seed))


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
    assert same(weights(whole.objective), weights(parts.objective))


class Slope(Objective):
    """Its loss is its only weight, which Adam then lowers by exactly the learning rate. It writes down what it sees."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = Forgetful()  # it is not used, so it has no gradient and does not move
        self.weight = nn.Parameter(torch.zeros((), dtype=torch.double))
        self.seen: list[tuple[float, float]] = []

    def losses(self, batch: Batch, generator: torch.Generator) -> dict[str, Tensor]:
        return {"weight": self.weight + 0}

    def after_step(self, progress: Tensor) -> None:
        self.seen.append((progress.item(), self.weight.item()))


def test_every_step_has_its_own_rate_and_tells_the_objective_how_far_it_is() -> None:
    objective = Slope()
    plan = Plan(steps=20, batch=2, rate=0.1, warmup=0.25, decay=0)
    trainer = Trainer(objective, Waves(), plan, torch.Generator())
    trainer.advance(7)
    trainer.advance(20)
    progress, weight = (torch.tensor(column) for column in zip(*objective.seen, strict=True))
    torch.testing.assert_close(progress, torch.arange(20) / 20)
    torch.testing.assert_close(-weight.diff(prepend=torch.zeros(1)), plan.rates(torch.device("cpu")))


@pytest.mark.parametrize("rate", [0.0, 1.5])
def test_a_rate_out_of_range_is_rejected(rate: float) -> None:
    with pytest.raises(ValidationError, match="rate"):
        Plan(steps=1, rate=rate)


def test_the_seed_decides_everything() -> None:
    one, same_one, other = make_trainer(seed=1), make_trainer(seed=1), make_trainer(seed=2)
    values = [trainer.advance(6)["reconstruction"] for trainer in (one, same_one, other)]
    assert values[0] == values[1] != values[2]
