"""Fault classification: which part of the bearing is damaged."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, get_args, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from neurophm.contracts.arrays import Double, Index, Single

type Part = Literal["outer_race", "inner_race", "ball", "cage"]
type Label = Part | Literal["healthy"]
PARTS: tuple[Part, ...] = get_args(Part.__value__)


@dataclass(frozen=True, slots=True)
class Records:
    """Rows of a classification task. A row is a record, or a window of one."""

    inputs: Single  # [rows, ...] indicators, representations or windows
    targets: Index  # [rows] position in `classes`; -1 when the label is hidden from the model
    bearings: NDArray[np.str_]  # [rows] the unit that never appears on two sides of a split
    records: Index  # [rows] record inside the bearing: the windows of one record are averaged before scoring
    classes: tuple[str, ...]


@runtime_checkable
class Classifier(Protocol):
    def probabilities(self, inputs: Single) -> Double:
        """[rows, classes], each row adding up to one."""
        ...


@runtime_checkable
class ClassifierEstimator(Protocol):
    def fit(self, train: Records, validation: Records, seed: int) -> Classifier: ...


def check_disjoint(*sides: Sequence[str]) -> None:
    """Fails if a bearing appears on two sides of a split."""
    seen: set[str] = set()
    for side in sides:
        shared = seen.intersection(side)
        if shared:
            raise ValueError(f"bearings on two sides of the split: {sorted(shared)}")
        seen.update(side)
