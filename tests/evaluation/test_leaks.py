"""Functions that look at the future, and others that only seem to."""

from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest
from scipy import signal

from neurophm.contracts.arrays import Double
from neurophm.contracts.life import LifeModel
from neurophm.contracts.trajectories import Trajectory
from neurophm.evaluation.leaks import check_prefix
from neurophm.health.alarm import smooth
from neurophm.life.rms_line import Params, build
from support import case

type Process = Callable[[Double], Double]


def noisy(rows: int = 64) -> Trajectory:
    whole = case(life=rows, start=30).trajectory
    level = whole.level + np.random.default_rng(0).normal(0, 0.05, whole.level.shape)
    return replace(whole, level=level)


def on_level(process: Process) -> Callable[[Trajectory], Double]:
    return lambda trajectory: process(trajectory.level)


HONEST: dict[str, Process] = {
    "minus the mean of the start": lambda x: x - x[:15].mean(axis=0),
    "highest so far": lambda x: np.maximum.accumulate(x, axis=0),
    "median of the last five": lambda x: smooth(x[:, 0], 5),
    "a filter that looks back": lambda x: signal.lfilter([0.2], [1, -0.8], x, axis=0),
}
CHEATING: dict[str, Process] = {
    "minimum and maximum": lambda x: (x - x.min(axis=0)) / (x.max(axis=0) - x.min(axis=0)),
    "global mean": lambda x: x - x.mean(axis=0),
    "centred moving mean": lambda x: np.convolve(x[:, 0], np.ones(3) / 3, "same"),
    "zero-phase filter": lambda x: signal.sosfiltfilt(signal.butter(2, 0.2, output="sos"), x, axis=0),
}


@pytest.mark.parametrize("process", HONEST.values(), ids=HONEST)
def test_what_only_uses_the_past_and_the_start_passes(process: Process) -> None:
    check_prefix(on_level(process), noisy())


@pytest.mark.parametrize("process", CHEATING.values(), ids=CHEATING)
def test_what_uses_the_future_is_found(process: Process) -> None:
    with pytest.raises(ValueError, match="it looks at the future: without the rows from 15 on, row"):
        check_prefix(on_level(process), noisy())


def test_a_model_that_answers_before_an_alarm_that_has_not_fired_is_found() -> None:
    """Its rows before the alarm are right, but they are only there because the alarm fires later."""

    def predict(trajectory: Trajectory) -> Double:
        nothing = np.full(len(trajectory.minutes), np.nan)
        return nothing if trajectory.alarm is None else np.ones(len(trajectory.minutes))

    whole = noisy()
    assert whole.alarm is not None
    with pytest.raises(ValueError, match=r"row 0 of toy/0 changes from 1\.0 to nan"):
        check_prefix(predict, whole)


def test_the_cut_at_the_alarm_is_always_tried() -> None:
    """A leak of a single row, the one before the alarm, in a bearing so long that evenly spaced cuts miss it."""
    whole = case(life=2000, start=500).trajectory
    assert whole.alarm is not None

    def predict(trajectory: Trajectory) -> Double:
        answers = np.zeros(len(trajectory.minutes))
        if trajectory.alarm is not None:
            answers[trajectory.alarm - 1] = 1
        return answers

    with pytest.raises(ValueError, match=f"without the rows from {whole.alarm} on, row {whole.alarm - 1} of toy/0"):
        check_prefix(predict, whole)


def test_the_line_of_the_demonstration_does_not_look_at_the_future() -> None:
    model: LifeModel = build(Params()).fit([case("toy/1"), case("toy/2", life=140), case("toy/3", life=80)], seed=0)
    check_prefix(model.predict, case("toy/0").trajectory)


def test_what_cannot_be_checked_is_an_error() -> None:
    whole = noisy()
    with pytest.raises(ValueError, match="63 predictions for the 64 rows of toy/0"):
        check_prefix(lambda t: t.minutes[1:], whole)
    with pytest.raises(ValueError, match="64 predictions for the first 15 rows"):
        check_prefix(lambda _: whole.minutes, whole)
    with pytest.raises(ValueError, match="nothing to remove after the first 64"):
        check_prefix(lambda t: t.minutes, whole, start=64)
