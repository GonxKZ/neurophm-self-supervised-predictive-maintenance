"""Predicts the representation of what comes later. Inspired by JEPA; it is neither I-JEPA nor V-JEPA.

The error is measured between representations, never between signals. If every row got the same vector it would be zero
and nothing would have been learnt. There are four ways to avoid that:

shared, sigreg           both sides use the same encoder, and SIGReg asks its vectors to look like a normal cloud
shared, sigreg, centred  the same after subtracting the mean of each bearing, so that telling them apart is not enough
shared, vicreg           each component has to vary, and no two of them may say the same
slow_copy                the target comes from a copy that follows the encoder slowly and receives no gradient, as in
                         arXiv:2006.07733
"""

import copy
import math
from typing import Annotated, ClassVar, Literal, Self

import torch
from pydantic import Field, model_validator
from torch import Tensor, nn
from torch.nn import functional as F

from neurophm.config import Strict
from neurophm.contracts.nn import Batch, Encoder, Objective, Pairing, required
from neurophm.objectives._parts import perceptron

_INVARIANCE = _VARIANCE = 25.0  # the published weights of VICReg; the one of the covariances is 1


class Params(Strict):
    target: Literal["slow_copy", "shared"] = "shared"
    regulariser: Literal["sigreg", "vicreg"] = "sigreg"
    centred: bool = False
    projection: Annotated[int, Field(ge=8)] = 64
    weight: Annotated[float, Field(ge=0, lt=1)] = 0.05  # of SIGReg
    directions: Annotated[int, Field(ge=1)] = 512  # of SIGReg, new ones at every step
    momentum: Annotated[float, Field(ge=0, lt=1)] = 0.996  # of the slow copy at the start; it ends at 1

    @model_validator(mode="after")
    def _used(self) -> Self:
        if self.target == "slow_copy" and (self.centred or self.regulariser != "sigreg"):
            raise ValueError("slow_copy does not use a regulariser, so there is nothing to centre or to change")
        return self


def sigreg(z: Tensor, directions: int, generator: torch.Generator) -> Tensor:
    """Epps-Pulley distance to a standard normal along random directions, with 17 nodes in [-5, 5] (arXiv:2511.08544).

    Written from its equation. It grows with the number of rows, and for vectors that are normal it is about 1.06.
    """
    axes = F.normalize(torch.randn(z.shape[1], directions, device=z.device, generator=generator), dim=0)
    nodes = torch.linspace(-5, 5, 17, device=z.device)
    normal = torch.exp(-nodes * nodes / 2)
    phase = (z @ axes)[..., None] * nodes
    error = ((phase.cos().mean(0) - normal) ** 2 + phase.sin().mean(0) ** 2) * normal
    return torch.trapezoid(error, nodes, dim=-1).mean() * len(z)


def vicreg(z: Tensor) -> Tensor:
    """What each component lacks to have a deviation of one, and what every two of them share (arXiv:2105.04906)."""
    z = z - z.mean(0)
    covariance = z.T @ z / (len(z) - 1)
    variance = covariance.diagonal()
    lacking = F.relu(1 - (variance + 1e-4).sqrt()).mean()
    shared = (covariance - variance.diag()).square().sum() / len(variance)
    return _VARIANCE * lacking + shared


def centre(z: Tensor, bearing: Tensor, bearings: int) -> Tensor:
    """Subtracts from each row the mean of its bearing in the batch.

    With matrix products: `index_add` adds in a different order each time on a GPU, and the run would not repeat.
    """
    member = (bearing[:, None] == torch.arange(bearings, device=z.device)).float()  # [batch, bearings]
    mean = (member.T @ z) / member.sum(0).clamp(min=1)[:, None]
    return z - member @ mean


class LatentForecast(Objective):
    pairing: ClassVar[Pairing] = Pairing.FUTURE

    def __init__(self, params: Params, encoder: Encoder) -> None:
        super().__init__()
        self.params, self.encoder = params, encoder
        size = params.projection
        self.project = perceptron(encoder.width, 256, size)
        self.predict = perceptron(size + 1, 256, size)
        self.slow: nn.Sequential | None = None
        if params.target == "slow_copy":
            self.slow = copy.deepcopy(nn.Sequential(encoder, self.project)).requires_grad_(False)

    def losses(self, batch: Batch, generator: torch.Generator) -> dict[str, Tensor]:
        now, guess, goal = self._sides(batch)
        error = F.mse_loss(guess, goal)
        if self.slow is not None:
            return {"forecast": error}
        with torch.autocast(goal.device.type, enabled=False):  # half precision would blur the phases of SIGReg
            pair = (now, goal)
            if self.params.centred:
                pair = tuple(centre(z, batch.bearing, batch.bearings) for z in pair)
            if self.params.regulariser == "vicreg":
                return {"forecast": _INVARIANCE * error, "spread": torch.stack([vicreg(z) for z in pair]).sum()}
            spread = torch.stack([sigreg(z, self.params.directions, generator) for z in pair]).mean()
        weight = self.params.weight
        return {"forecast": (1 - weight) * error, "spread": weight * spread}

    @torch.no_grad()
    def errors(self, batch: Batch) -> Tensor:
        _, guess, goal = self._sides(batch)
        return (guess - goal).square().mean(1)

    def _sides(self, batch: Batch) -> tuple[Tensor, Tensor, Tensor]:
        """The representation of the present, the one that is forecast from it and the one that came true."""
        now = self.project(self.encoder(batch.x)).float()
        guess = self.predict(torch.cat([now, required(batch.gap, "gap")[:, None]], 1)).float()
        later = required(batch.y, "y")
        if self.slow is None:
            return now, guess, self.project(self.encoder(later)).float()
        with torch.no_grad():  # nothing else keeps the size of the copy, so each of its vectors is brought to one
            return now, guess, F.layer_norm(self.slow(later).float(), (self.params.projection,))

    @torch.no_grad()
    def after_step(self, progress: Tensor) -> None:
        if self.slow is not None:
            step = (1 - self.params.momentum) * (1 + torch.cos(math.pi * progress)) / 2
            live = nn.Sequential(self.encoder, self.project).parameters()
            for slow, fast in zip(self.slow.parameters(), live, strict=True):
                slow.lerp_(fast, step)


def build(params: Params, encoder: Encoder) -> Objective:
    return LatentForecast(params, encoder)
