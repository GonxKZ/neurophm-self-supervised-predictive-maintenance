"""A straight line from the level of vibration to log(1 + minutes left): two parameters, and hard to beat."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Annotated

import numpy as np
from pydantic import Field

from neurophm.config import Strict, UserError
from neurophm.contracts.arrays import Double
from neurophm.contracts.bundle import LinearHead
from neurophm.contracts.life import to_log
from neurophm.contracts.trajectories import Case, Trajectory
from neurophm.health.features import LEVEL_FEATURES, level_features


class Params(Strict):
    # Standard deviations between the median and the 0.1 and 0.9 quantiles of a normal
    spread: Annotated[float, Field(gt=0, le=10)] = 1.28


@dataclass(frozen=True, slots=True)
class Line:
    slope: float
    offset: float
    deviation: float

    def predict(self, trajectory: Trajectory) -> Double:
        middle = self.offset + self.slope * level_features(trajectory)[:, 0]
        quantiles = middle[:, None] + self.deviation * np.array([-1.0, 0.0, 1.0])
        started = len(middle) if trajectory.alarm is None else trajectory.alarm
        quantiles[:started] = np.nan
        return quantiles

    def head(self) -> LinearHead:
        """The same line in the form that an exported model carries."""
        return LinearHead(
            columns=LEVEL_FEATURES[:1],
            centre=(0.0,),
            scale=(1.0,),
            weights=((self.slope,),) * 3,
            bias=(self.offset - self.deviation, self.offset, self.offset + self.deviation),
        )


@dataclass(frozen=True, slots=True)
class LineEstimator:
    params: Params

    def fit(self, train: Sequence[Case], seed: int) -> Line:
        xs: list[Double] = []
        ys: list[Double] = []
        weights: list[Double] = []
        for case in train:
            start = case.trajectory.alarm
            if start is None or not case.ending.failed:
                continue
            x = level_features(case.trajectory)[start:-1, 0]
            y = to_log(case.ending.remaining(case.trajectory.minutes))[start:-1]
            known = np.isfinite(x)  # a single NaN would spread to the whole line
            if known.any():
                xs.append(x[known])
                ys.append(y[known])
                weights.append(np.full(known.sum(), 1 / known.sum()))
        if not xs:
            raise UserError("no training bearing failed after an alarm, so there is nothing to learn a line from")
        x, y, w = np.concatenate(xs), np.concatenate(ys), np.concatenate(weights)
        mx, my = np.average(x, weights=w), np.average(y, weights=w)
        spread = np.average((x - mx) ** 2, weights=w)
        slope = float(np.average((x - mx) * (y - my), weights=w) / spread) if spread > 0 else 0.0
        residual = y - (my + slope * (x - mx))
        return Line(
            slope, float(my - slope * mx), self.params.spread * float(np.sqrt(np.average(residual**2, weights=w)))
        )


def build(params: Params) -> LineEstimator:
    return LineEstimator(params)
