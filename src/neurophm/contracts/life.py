"""Models of remaining life."""

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import numpy as np

from neurophm.contracts.arrays import Double
from neurophm.contracts.trajectories import Case, Trajectory

QUANTILES = (0.1, 0.5, 0.9)


def to_log(minutes: Double) -> Double:
    """log(1 + minutes), the scale in which every model learns and every bound is computed."""
    return np.log1p(np.maximum(minutes, 0.0))


def from_log(values: Double) -> Double:
    return np.expm1(np.maximum(values, 0.0))


@runtime_checkable
class LifeModel(Protocol):
    def predict(self, trajectory: Trajectory) -> Double:
        """[rows, 3]: the quantiles of log(1 + minutes left), in increasing order.

        Rows before the alarm are NaN. Row k may only use rows up to k, which `check_prefix` verifies.
        """
        ...


@runtime_checkable
class LifeEstimator(Protocol):
    def fit(self, train: Sequence[Case], seed: int) -> LifeModel:
        """Learns from whole bearings, each with the same weight. It never receives the ones that score."""
        ...
