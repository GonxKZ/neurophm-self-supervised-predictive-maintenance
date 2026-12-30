"""What each contrastive objective rewards, with representations that only know one thing about each row."""

import math

import torch
from torch import Tensor, nn

from neurophm.components import create
from neurophm.config import Choice
from neurophm.contracts.nn import Batch, Encoder, Objective

BEARINGS, ROWS = 4, 8


class Reads(Encoder):
    """It only sees one of the numbers of its input, and has a vector for each of its values."""

    def __init__(self, position: int) -> None:
        super().__init__()
        self.inputs, self.length, self.width = 1, 2, 32
        self.position = position
        self.vectors = nn.Parameter(torch.randn(BEARINGS * ROWS, 32))

    def forward(self, x: Tensor) -> Tensor:
        return self.vectors[x[:, 0, self.position].long()]


def make_batch() -> Batch:
    """Every bearing at the same eight instants. The input holds the number of the bearing and that of the instant."""
    bearing = torch.arange(BEARINGS).repeat_interleave(ROWS)
    instant = torch.arange(ROWS).repeat(BEARINGS)
    x = torch.stack([bearing, instant], 1).float()[:, None]
    return Batch(x=x, bearing=bearing, bearings=BEARINGS, y=x, minute=20.0 * instant)


def trained(objective: str, position: int) -> tuple[float, float]:
    """The first loss and the last one."""
    torch.manual_seed(0)
    method = create("objectives", Choice(name=objective), Objective, encoder=Reads(position))
    optimiser = torch.optim.Adam(method.parameters(), 1e-2)
    batch, generator = make_batch(), torch.Generator().manual_seed(0)
    history: list[float] = []
    for _ in range(100):
        (loss,) = method.losses(batch, generator).values()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        history.append(loss.item())
    return history[0], history[-1]


def test_knowing_only_the_bearing_is_worth_nothing_to_the_temporal_contrast() -> None:
    """Its negatives are rows of the same bearing, and for such a representation all of them are the same row."""
    chance = math.log(ROWS)
    first, last = trained("temporal_contrastive", position=0)
    assert math.isclose(first, chance, rel_tol=1e-5)
    assert math.isclose(last, chance, rel_tol=1e-5)
    assert trained("temporal_contrastive", position=1)[1] < 0.6 * chance  # and knowing the instant is


def test_knowing_only_the_bearing_is_worth_a_lot_to_the_usual_contrast() -> None:
    """It only hesitates between the rows of the bearing: 2.1, when chance is the logarithm of all the rows, 3.5."""
    _, last = trained("contrastive", position=0)
    assert math.isclose(last, math.log(ROWS), rel_tol=0.05)


def test_the_partner_of_a_row_is_the_view_with_its_number() -> None:
    """With the views in another order there is nothing to learn, so it would not be enough to compare any two."""
    torch.manual_seed(0)
    method = create("objectives", Choice(name="contrastive"), Objective, encoder=Reads(1))
    x = torch.stack([torch.zeros(8), torch.arange(8)], 1)[:, None]
    bearing = torch.zeros(8, dtype=torch.long)
    generator = torch.Generator()
    right = method.losses(Batch(x, bearing, 1, y=x), generator)["contrast"]
    wrong = method.losses(Batch(x, bearing, 1, y=x.roll(1, 0)), generator)["contrast"]
    assert right < wrong


def test_the_time_gap_is_measured_in_octaves_of_minutes() -> None:
    torch.manual_seed(0)
    method = create("objectives", Choice(name="time_gap"), Objective, encoder=Reads(1))
    nn.init.zeros_(method.get_parameter("head.2.weight"))
    nn.init.ones_(method.get_parameter("head.2.bias"))  # it always answers one, which is two minutes
    x = make_batch().x[:4]
    batch = Batch(x, torch.zeros(4, dtype=torch.long), 1, y=x, gap=torch.tensor([0.0, 1.0, 3.0, 6.0]))
    assert method.losses(batch, torch.Generator())["gap"].item() == (1 + 0 + 4 + 25) / 4
