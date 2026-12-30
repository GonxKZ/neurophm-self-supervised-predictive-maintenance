"""Recording the step as a CUDA graph changes no weight of any network. It needs a GPU: elsewhere it is skipped."""

import pytest
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from networks.levels import LEVELS, NETWORKS, Level
from neurophm.contracts.nn import Batch, Encoder, Objective, Pairing
from neurophm.training.step import Plan, Trainer

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="it needs a GPU")


class Rows:
    """Noise at two levels, and which of them each row has."""

    def __init__(self, level: Level) -> None:
        self.shape = (level.inputs, level.length)

    def batch(self, size: int, pairing: Pairing, generator: torch.Generator) -> Batch:
        assert pairing is Pairing.NONE
        loud = torch.randint(0, 2, (size,), generator=generator, device=generator.device)
        noise = torch.randn(size, *self.shape, generator=generator, device=generator.device)
        return Batch(x=(1 + loud)[:, None, None] * noise, bearing=loud, bearings=2, target=loud)


class Loudness(Objective):
    def __init__(self, encoder: Encoder) -> None:
        super().__init__()
        self.encoder, self.head = encoder, nn.Linear(encoder.width, 2)

    def losses(self, batch: Batch, generator: torch.Generator) -> dict[str, Tensor]:
        assert batch.target is not None
        return {"loudness": F.cross_entropy(self.head(self.encoder(batch.x)).float(), batch.target)}


def weights_after(steps: int, level: Level, name: str, *, record: bool) -> list[Tensor]:
    torch.manual_seed(0)
    objective = Loudness(level.build(name)).cuda()
    generator = torch.Generator("cuda").manual_seed(0)
    trainer = Trainer(objective, Rows(level), Plan(steps=20, batch=64), generator, record=record)
    trainer.advance(steps)
    assert (trainer.graph is not None) is record
    return [p.detach().clone() for p in objective.parameters()]


@pytest.mark.parametrize("level", LEVELS, ids=lambda level: level.name)
@pytest.mark.parametrize("name", NETWORKS)
def test_the_recorded_step_gives_the_same_weights(level: Level, name: str) -> None:
    initial = weights_after(0, level, name, record=False)
    launched = weights_after(20, level, name, record=False)
    recorded = weights_after(20, level, name, record=True)
    assert not any(torch.equal(before, after) for before, after in zip(initial, launched, strict=True))
    assert all(torch.equal(one, other) for one, other in zip(launched, recorded, strict=True))
