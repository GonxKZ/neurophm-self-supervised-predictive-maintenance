"""The straight line from the level to the logarithm of the minutes left."""

from dataclasses import replace

import numpy as np
import pytest

from neurophm.components import create
from neurophm.config import Choice, UserError
from neurophm.contracts.arrays import Double
from neurophm.contracts.life import LifeEstimator, LifeModel, from_log, to_log
from neurophm.contracts.trajectories import Case, Ending
from neurophm.health.features import LEVEL_FEATURES, level_features
from neurophm.life.rms_line import Params, build
from neurophm.serving.assess import apply
from support import case


@pytest.fixture(scope="module")
def cases() -> list[Case]:
    return [case(f"toy/{i}", life=60 + 10 * i, start=22 + 3 * i) for i in range(6)]


def fit(train: list[Case]) -> LifeModel:
    return create("life", Choice(name="rms_line"), LifeEstimator).fit(train, seed=0)


def test_it_beats_a_constant_on_a_bearing_that_it_has_not_seen(cases: list[Case]) -> None:
    *train, test = cases
    start = test.trajectory.alarm
    assert start is not None
    predicted = from_log(fit(train).predict(test.trajectory))[start:-1]
    left = test.ending.remaining(test.trajectory.minutes)[start:-1]
    after = [c.ending.remaining(c.trajectory.minutes)[c.trajectory.alarm : -1] for c in train]
    constant = np.median(np.concatenate(after))
    assert np.abs(predicted[:, 1] - left).mean() < np.abs(constant - left).mean()
    assert (np.diff(predicted, axis=1) > 0).all()


def test_it_does_not_answer_before_the_alarm(cases: list[Case]) -> None:
    *train, test = cases
    start = test.trajectory.alarm
    quantiles = fit(train).predict(test.trajectory)
    assert quantiles.shape == (len(test.trajectory.minutes), 3)
    np.testing.assert_array_equal(np.isnan(quantiles[:, 1]), np.arange(len(quantiles)) < (start or 0))
    assert np.isnan(fit(train).predict(replace(test.trajectory, alarm=None))).all()


def test_only_the_bearings_that_failed_after_an_alarm_teach(cases: list[Case]) -> None:
    *train, test = cases
    stopped = replace(cases[0], ending=Ending(500.0, failed=False))
    silent = replace(cases[1], trajectory=replace(cases[1].trajectory, alarm=None))
    expected = fit(train).predict(test.trajectory)
    np.testing.assert_array_equal(fit([*train, stopped, silent]).predict(test.trajectory), expected)
    with pytest.raises(UserError, match="no training bearing failed after an alarm"):
        fit([stopped, silent])


@pytest.mark.parametrize("spread", [-1.28, 0.0, 1e30])
def test_the_quantiles_are_in_order_and_finite(spread: float) -> None:
    with pytest.raises(UserError, match="spread: Input should be"):
        create("life", Choice(name="rms_line", params={"spread": spread}), LifeEstimator)


def test_the_rows_without_a_level_teach_nothing(cases: list[Case]) -> None:
    """After five of them in a row, the smoothed level is not known either."""
    first, *others, test = cases
    assert first.trajectory.alarm is not None
    level = first.trajectory.level.copy()
    level[first.trajectory.alarm + 4 :][:7] = np.nan
    gap = replace(first, trajectory=replace(first.trajectory, level=level))
    assert np.isnan(level_features(gap.trajectory)[first.trajectory.alarm :, 0]).sum() == 3
    expected = fit([first, *others]).predict(test.trajectory)
    np.testing.assert_allclose(fit([gap, *others]).predict(test.trajectory), expected, rtol=0.02)
    level[first.trajectory.alarm - 4 :] = np.nan
    np.testing.assert_array_equal(fit([gap, *others]).predict(test.trajectory), fit(others).predict(test.trajectory))


def test_every_bearing_weighs_the_same_whatever_it_lasted(cases: list[Case]) -> None:
    """With one flat bearing of each length, the answer is the mean of both, not of all their rows."""
    flat = [replace(c, trajectory=replace(c.trajectory, level=0 * c.trajectory.level)) for c in (cases[0], cases[5])]
    each = [to_log(c.ending.remaining(c.trajectory.minutes))[c.trajectory.alarm : -1].mean() for c in flat]
    middle = fit(flat).predict(flat[0].trajectory)[-1, 1]
    np.testing.assert_allclose(middle, np.mean(each))


def test_the_service_gets_the_same_answer_from_the_exported_line(cases: list[Case]) -> None:
    *train, test = cases
    line = build(Params()).fit(train, seed=0)
    columns: dict[str, Double] = dict(zip(LEVEL_FEATURES, level_features(test.trajectory).T, strict=True))
    start = test.trajectory.alarm
    exported = apply(line.head(), columns).T[start:]
    np.testing.assert_allclose(exported, line.predict(test.trajectory)[start:], rtol=1e-12)
    assert len(exported) > 20


def test_the_logarithm_and_its_inverse_never_give_negative_minutes() -> None:
    np.testing.assert_allclose(from_log(to_log(np.array([0.0, 1.0, 500.0]))), [0.0, 1.0, 500.0])
    np.testing.assert_array_equal(from_log(np.array([-3.0, -np.inf])), 0.0)
