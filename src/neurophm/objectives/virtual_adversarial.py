"""Virtual adversarial training: labels, and an answer that small changes of the input do not move (arXiv:1704.03976).

For each row, with a label or without it, it looks for the small change that alters the answer the most, and penalises
that alteration.
"""

from typing import Annotated

import torch
from pydantic import Field
from torch import Tensor

from neurophm.config import Strict
from neurophm.contracts.nn import Batch, Encoder, Objective
from neurophm.objectives.supervised import Supervised, label_loss


class Adversary(Strict):
    radius: Annotated[float, Field(gt=0)] = 0.1  # RMS of the change. That of a window of vibration is one
    probe: Annotated[float, Field(gt=0)] = 0.1  # RMS of the change from which each iteration starts
    iterations: Annotated[int, Field(ge=1)] = 1  # of the power method
    weight: Annotated[float, Field(ge=0)] = 1.0


class Params(Adversary):
    classes: Annotated[int, Field(ge=2)] = 2


def disagreement(one: Tensor, other: Tensor) -> Tensor:
    """[rows] KL(p || q) between the probabilities of two answers."""
    p, q = one.log_softmax(1), other.log_softmax(1)
    return (p.exp() * (p - q)).sum(1)


def _sized(change: Tensor, level: float) -> Tensor:
    """The same direction in every row, with that RMS. A row of zeros stays as it is."""
    tiny = torch.finfo(change.dtype).tiny
    change = change / change.abs().amax((1, 2), keepdim=True).clamp(min=tiny)  # or its squares could vanish
    return change * (level / change.square().mean((1, 2), keepdim=True).sqrt().clamp(min=tiny))


class VirtualAdversarial(Supervised):
    def __init__(self, settings: Adversary, classes: int, encoder: Encoder) -> None:
        super().__init__(classes, encoder)
        self.settings = settings

    def adversary(self, x: Tensor, answers: Tensor, generator: torch.Generator) -> Tensor:
        """The change of `x` with the chosen size that moves the answers the most, by the power method."""
        change = torch.randn(x.shape, device=x.device, generator=generator)
        with torch.enable_grad():  # also when the loss is only being measured
            for _ in range(self.settings.iterations):
                change = _sized(change, self.settings.probe).requires_grad_()
                (change,) = torch.autograd.grad(disagreement(answers, self.answers(x + change)).sum(), change)
        return _sized(change, self.settings.radius)

    def losses(self, batch: Batch, generator: torch.Generator) -> dict[str, Tensor]:
        answers = self.answers(batch.x)
        fixed = answers.detach()
        changed = self.answers(batch.x + self.adversary(batch.x, fixed, generator))
        return {
            "labels": label_loss(answers, batch),
            "smoothness": self.settings.weight * disagreement(fixed, changed).mean(),
        }


def build(params: Params, encoder: Encoder) -> Objective:
    return VirtualAdversarial(params, params.classes, encoder)
