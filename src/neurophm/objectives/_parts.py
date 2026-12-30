"""Pieces that several objectives share."""

from torch import Tensor, nn
from torch.nn import functional as F


def perceptron(enter: int, hidden: int, leave: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(enter, hidden), nn.GELU(), nn.Linear(hidden, leave))


def similarities(one: Tensor, other: Tensor, temperature: float) -> Tensor:
    """[rows, rows] Cosine of every row of one with every row of the other, divided by the temperature."""
    return F.normalize(one.float(), dim=1) @ F.normalize(other.float(), dim=1).T / temperature


def row_errors(rebuilt: Tensor, x: Tensor) -> Tensor:
    """[rows] Mean square of the error of each whole window."""
    return (rebuilt.float() - x.flatten(1)).square().mean(1)
