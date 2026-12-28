"""Predicts the representation of what comes later. Inspired by JEPA; it is neither I-JEPA nor V-JEPA.

The error is measured between representations, never between signals. Without a slow copy of the encoder,
SIGReg (arXiv:2511.08544, written from its equation) keeps the representations from collapsing.
"""

import copy
import math
from typing import Annotated, Literal

import torch
from pydantic import Field
from torch import Tensor, nn
from torch.nn import functional as F

from neurophm.config import Strict
from neurophm.contracts.nn import Batch, Encoder, Objective, Pairing, required


class Params(Strict):
    target: Literal["slow_copy", "shared"] = "shared"
    centred: bool = False  # subtract the mean of each bearing before SIGReg, so that identity stops counting
    projection: Annotated[int, Field(ge=8)] = 64
    weight: Annotated[float, Field(ge=0, lt=1)] = 0.05
    directions: Annotated[int, Field(ge=1)] = 512
    momentum: Annotated[float, Field(ge=0, lt=1)] = 0.996


def sigreg(z: Tensor, directions: int, generator: torch.Generator) -> Tensor:
    """Epps-Pulley distance to a standard normal along random directions, with 17 nodes in [-5, 5]."""
    axes = F.normalize(torch.randn(z.shape[1], directions, device=z.device, generator=generator), dim=0)
    nodes = torch.linspace(-5, 5, 17, device=z.device)
    normal = torch.exp(-nodes * nodes / 2)
    phase = (z @ axes)[..., None] * nodes
    error = ((phase.cos().mean(0) - normal) ** 2 + phase.sin().mean(0) ** 2) * normal
    return torch.trapezoid(error, nodes, dim=-1).mean() * len(z)


def centre(z: Tensor, bearing: Tensor, bearings: int) -> Tensor:
    """Subtracts from each row the mean of its bearing in the batch.

    With matrix products: `index_add` adds in a different order each time on a GPU, and the run would not repeat.
    """
    member = (bearing[:, None] == torch.arange(bearings, device=z.device)).float()  # [batch, bearings]
    mean = (member.T @ z) / member.sum(0).clamp(min=1)[:, None]
    return z - member @ mean


class LatentForecast(Objective):
    pairing = Pairing.FUTURE

    def __init__(self, params: Params, encoder: Encoder) -> None:
        super().__init__()
        self.params, self.encoder = params, encoder
        size = params.projection
        self.project = nn.Sequential(nn.Linear(encoder.width, 256), nn.GELU(), nn.Linear(256, size))
        self.predict = nn.Sequential(nn.Linear(size + 1, 256), nn.GELU(), nn.Linear(256, size))
        self.slow = copy.deepcopy(nn.Sequential(encoder, self.project)).requires_grad_(False)

    def losses(self, batch: Batch, generator: torch.Generator) -> dict[str, Tensor]:
        now = self.project(self.encoder(batch.x))
        guess = self.predict(torch.cat([now, required(batch.gap, "gap")[:, None]], 1)).float()
        later = required(batch.y, "y")
        if self.params.target == "slow_copy":
            with torch.no_grad():
                goal = F.layer_norm(self.slow(later).float(), (self.params.projection,))
            return {"forecast": F.smooth_l1_loss(guess, goal)}
        goal = self.project(self.encoder(later)).float()
        with torch.autocast(goal.device.type, enabled=False):  # half precision would blur the phases of SIGReg
            pair = (now.float(), goal)
            if self.params.centred:
                pair = tuple(centre(z, batch.bearing, batch.bearings) for z in pair)
            spread = torch.stack([sigreg(z, self.params.directions, generator) for z in pair]).mean()
        weight = self.params.weight
        return {"forecast": (1 - weight) * F.mse_loss(guess, goal), "spread": weight * spread}

    @torch.no_grad()
    def errors(self, batch: Batch) -> Tensor:
        now = self.project(self.encoder(batch.x))
        guess = self.predict(torch.cat([now, required(batch.gap, "gap")[:, None]], 1)).float()
        later = required(batch.y, "y")
        if self.params.target == "slow_copy":
            goal = F.layer_norm(self.slow(later).float(), (self.params.projection,))
        else:
            goal = self.project(self.encoder(later)).float()
        return (guess - goal).square().mean(1)

    @torch.no_grad()
    def after_step(self, progress: Tensor) -> None:
        if self.params.target == "slow_copy":
            step = (1 - self.params.momentum) * (1 + torch.cos(math.pi * progress)) / 2
            live = nn.Sequential(self.encoder, self.project).parameters()
            for slow, fast in zip(self.slow.parameters(), live, strict=True):
                slow.lerp_(fast, step)


def build(params: Params, encoder: Encoder) -> Objective:
    return LatentForecast(params, encoder)
