"""The threshold of a detector, from its training bearings only and with the same criterion for all of them."""

from collections.abc import Sequence

import numpy as np

from neurophm.contracts.arrays import Double
from neurophm.contracts.trajectories import Case
from neurophm.evaluation.detection import episodes, trials


def false_alarm_threshold(cases: Sequence[Case], scores: Sequence[Double], healthy_hours: float = 24.0) -> float:
    """The last one, going down from the highest, with at most one false alarm for every `healthy_hours` of training.

    The alarm is on while the score is above it. Only the hours without alarm count, and it stops at the first excess:
    otherwise a detector that never goes quiet would have a single episode per bearing, and would be the best of all.
    """
    training = [(trial, trial.healthy()) for trial in trials(cases, scores)]
    values = np.unique(np.concatenate([trial.scores[healthy] for trial, healthy in training]))
    if not len(values):
        raise ValueError("the training bearings have no healthy hour after their start")
    lowest = float(values[-1])  # with the highest one the alarm never fires
    for value in values[::-1].tolist():
        fired, quiet = 0, 0.0
        for trial, healthy in training:
            alarm = healthy & (trial.scores > value)
            fired += episodes(trial, alarm)
            quiet += float((healthy & ~alarm).sum()) * trial.step / 60
        if fired * healthy_hours > quiet:
            break
        lowest = value
    return lowest
