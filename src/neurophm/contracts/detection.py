"""Detectors: how far a bearing has moved from its own healthy start."""

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from neurophm.contracts.arrays import Double
from neurophm.contracts.trajectories import Case, Trajectory


@runtime_checkable
class Detector(Protocol):
    threshold: float  # fixed while fitting; the evaluation does not accept another one

    def score(self, trajectory: Trajectory) -> Double:
        """[rows]: larger means further from the healthy start. Row k only uses rows up to k."""
        ...


@runtime_checkable
class DetectorEstimator(Protocol):
    def fit(self, train: Sequence[Case], seed: int) -> Detector: ...
