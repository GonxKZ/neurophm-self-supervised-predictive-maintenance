"""Learning from the labels that are known and, with VAT, also from the rows without one."""

import math
from dataclasses import replace

import pytest
import torch
from torch import Tensor, nn

from neurophm.components import create
from neurophm.config import Choice
from neurophm.contracts.nn import Batch, Encoder, Objective
from neurophm.objectives.supervised import Supervised
from neurophm.objectives.virtual_adversarial import VirtualAdversarial, disagreement


class Raw(Encoder):
    """The input itself, so that the whole model is a line and its answers can be worked out."""

    def __init__(self) -> None:
        super().__init__()
        self.inputs, self.length, self.width = 2, 8, 16

    def forward(self, x: Tensor) -> Tensor:
        return x.flatten(1)


def make_batch(rows: int = 6) -> Batch:
    x = torch.randn(rows, 2, 8, generator=torch.Generator().manual_seed(0))
    return Batch(x, torch.zeros(rows, dtype=torch.long), 1, target=torch.arange(rows) % 3)


def random() -> torch.Generator:
    return torch.Generator().manual_seed(1)


def test_without_knowing_anything_the_loss_is_that_of_the_uniform_answer() -> None:
    method = create("objectives", Choice(name="supervised", params={"classes": 3}), Supervised, encoder=Raw())
    nn.init.zeros_(method.head.weight)
    nn.init.zeros_(method.head.bias)
    assert method.losses(make_batch(), random())["labels"].item() == pytest.approx(math.log(3))


@pytest.mark.parametrize("name", ["supervised", "virtual_adversarial"])
def test_a_hidden_label_never_counts(name: str) -> None:
    torch.manual_seed(0)
    method = create("objectives", Choice(name=name, params={"classes": 3}), Supervised, encoder=Raw())
    batch = make_batch()
    known = torch.tensor([True, True, False, True, False, False])
    hidden = replace(batch, known=known)
    value = method.losses(hidden, random())["labels"]
    few = replace(batch, x=batch.x[known], target=torch.arange(6)[known] % 3, bearing=batch.bearing[known])
    torch.testing.assert_close(value, method.losses(few, random())["labels"])
    for other in (0, -1):  # -1 is how `Records` writes that there is no label
        moved = replace(hidden, target=torch.where(known, torch.arange(6) % 3, other))
        assert torch.equal(method.losses(moved, random())["labels"], value)
    none = method.losses(replace(batch, known=torch.zeros(6, dtype=torch.bool)), random())["labels"]
    assert none.item() == 0  # and not NaN, which would be the mean of no rows


def test_the_adversary_finds_the_direction_that_changes_the_answer_the_most() -> None:
    """With two classes and a linear model it is the difference between the weights of the classes."""
    torch.manual_seed(0)
    choice = Choice(name="virtual_adversarial", params={"radius": 0.3})
    method = create("objectives", choice, VirtualAdversarial, encoder=Raw())
    x = make_batch().x
    answers = method.answers(x).detach()
    change = method.adversary(x, answers, random())
    weight = method.head.weight.detach()
    cosine = nn.functional.cosine_similarity(change.flatten(1), (weight[1] - weight[0])[None])
    torch.testing.assert_close(cosine.abs(), torch.ones(6), atol=1e-3, rtol=0)
    torch.testing.assert_close(change.square().mean((1, 2)).sqrt(), torch.full((6,), 0.3))

    batch = replace(make_batch(), target=torch.zeros(6, dtype=torch.long), known=torch.zeros(6, dtype=torch.bool))
    expected = disagreement(answers, method.answers(x + change)).mean()
    torch.testing.assert_close(method.losses(batch, random())["smoothness"], expected)


def test_the_loss_can_be_measured_without_gradients() -> None:
    method = create("objectives", Choice(name="virtual_adversarial"), Objective, encoder=Raw())
    batch = replace(make_batch(), target=torch.zeros(6, dtype=torch.long))
    expected = method.losses(batch, random())
    with torch.no_grad():
        found = method.losses(batch, random())
    assert all(torch.equal(found[name], value) for name, value in expected.items())


def test_in_a_network_the_adversary_beats_chance() -> None:
    torch.manual_seed(0)
    network = Choice(name="patch_transformer", params={"patch": 8, "width": 16, "depth": 1})
    encoder = create("networks", network, Encoder, inputs=1, length=64)
    method = create("objectives", Choice(name="virtual_adversarial"), VirtualAdversarial, encoder=encoder)
    x = torch.randn(64, 1, 64, generator=random())
    answers = method.answers(x).detach()
    change = method.adversary(x, answers, random())
    level = change.square().mean((1, 2), keepdim=True).sqrt()
    noise = torch.randn(x.shape, generator=random())
    noise = noise * level / noise.square().mean((1, 2), keepdim=True).sqrt()
    found, chance = (disagreement(answers, method.answers(x + d)).mean().item() for d in (change, noise))
    assert found > 5 * chance


def test_the_adversary_does_not_train_the_answer_that_it_starts_from() -> None:
    """Otherwise the network could lower the term by moving the clean answer towards the disturbed one."""
    torch.manual_seed(0)
    choice = Choice(name="virtual_adversarial", params={"weight": 2.0})
    method = create("objectives", choice, VirtualAdversarial, encoder=Raw())
    batch = replace(make_batch(), target=torch.zeros(6, dtype=torch.long), known=torch.zeros(6, dtype=torch.bool))
    method.losses(batch, random())["smoothness"].backward()
    given = method.head.weight.grad
    assert given is not None

    answers = method.answers(batch.x).detach()
    change = method.adversary(batch.x, answers, random())
    method.zero_grad()
    (2 * disagreement(answers, method.answers(batch.x + change)).mean()).backward()
    expected = method.head.weight.grad
    assert expected is not None
    torch.testing.assert_close(given, expected)


@pytest.mark.parametrize("bias", [0.0, 60.0, 400.0])
def test_the_change_always_has_the_size_that_was_asked_for(bias: float) -> None:
    """Also in a very sure model, whose gradients are so small that their squares are zero, or they are zero too."""
    torch.manual_seed(0)
    method = create("objectives", Choice(name="virtual_adversarial"), VirtualAdversarial, encoder=Raw())
    with torch.no_grad():
        method.head.bias.copy_(torch.tensor([bias, 0]))
    x = make_batch().x
    size = method.adversary(x, method.answers(x).detach(), random()).square().mean((1, 2)).sqrt()
    expected = 0.0 if bias == 400 else method.settings.radius
    torch.testing.assert_close(size, torch.full((6,), expected))


def test_a_model_that_nothing_moves_has_no_adversary_and_no_nan() -> None:
    choice = Choice(name="virtual_adversarial")
    method = create("objectives", choice, VirtualAdversarial, encoder=Raw())
    nn.init.zeros_(method.head.weight)  # nothing changes its answer
    batch = replace(make_batch(), target=torch.zeros(6, dtype=torch.long))
    terms = method.losses(batch, random())
    assert terms["smoothness"].item() == 0
    sum(terms.values(), torch.zeros(())).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in method.parameters())


def test_both_objectives_share_the_model_that_is_kept() -> None:
    for name in ("supervised", "virtual_adversarial"):
        method = create("objectives", Choice(name=name, params={"classes": 5}), Objective, encoder=Raw())
        assert isinstance(method, Supervised)
        assert method.answers(make_batch().x).shape == (6, 5)
