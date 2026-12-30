"""The alarm of one bearing, with the cases that a real machine brings: stops, lost sensors and a bad start."""

import numpy as np
import pytest

from neurophm.config import UserError
from neurophm.contracts.arrays import Double
from neurophm.contracts.health import HealthRule
from neurophm.health.alarm import first_alarm, healthy, levels, smooth, smooth_sensors, stable_start
from neurophm.health.clock import running_minutes

RULE = HealthRule(healthy_minutes=10, least_records=10)
MINUTES = np.arange(40, dtype=np.float64)
NAN = float("nan")


def steps(*parts: tuple[int, float]) -> Double:
    """RMS made of flat stretches: (records, value)."""
    return np.concatenate([np.full(count, value) for count, value in parts])[:, None]


def alarm(rms: Double, rule: HealthRule = RULE, minutes: Double = MINUTES) -> int | None:
    return first_alarm(minutes, levels(minutes, rms, rule), rule)


def test_the_alarm_needs_five_smoothed_records_in_a_row_above_the_healthy_level() -> None:
    # The median of the last five passes the threshold at the third loud record, 22, and the fifth in a row is 26
    assert alarm(steps((20, 1.0), (20, 1.6))) == 26
    assert alarm(steps((20, 1.0), (20, 1.4))) is None
    # Five loud records keep the median up from 22 to 26; four, only from 22 to 25
    assert alarm(steps((20, 1.0), (5, 1.6), (15, 1.0))) == 26
    assert alarm(steps((20, 1.0), (4, 1.6), (16, 1.0))) is None


def test_isolated_peaks_do_not_fire_the_alarm() -> None:
    rms = steps((40, 1.0))
    rms[12::3] = 50.0
    assert alarm(rms) is None


def test_the_alarm_never_fires_inside_the_healthy_start() -> None:
    assert alarm(steps((4, 1.0), (36, 9.0))) is None  # most of the start is loud, so that is its level
    assert alarm(steps((6, 1.0), (34, 9.0))) == 14  # the first five records after the start


def test_the_first_sensor_that_leaves_its_level_decides() -> None:
    rms = np.hstack([steps((30, 1.0), (10, 2.0)), steps((20, 5.0), (20, 50.0))])
    assert alarm(rms) == 26
    assert alarm(rms[:, :1]) == 36


def test_a_lost_sensor_neither_fires_nor_hides_the_alarm() -> None:
    rms = np.hstack([steps((20, 1.0), (20, 1.6))] * 2)
    rms[15:, 1] = np.nan
    assert alarm(rms) == 26
    rms[22, 0] = np.nan  # a record less: the count goes on with those that arrive
    assert alarm(rms) == 27


def test_a_sensor_without_a_healthy_start_has_no_level() -> None:
    """It began to work later, or gave zero: there is nothing to compare it with."""
    rms = np.hstack([steps((40, 1.0)), steps((12, NAN), (28, 9.0)), steps((40, 0.0))])
    level = levels(MINUTES, rms, RULE)
    np.testing.assert_array_equal(level[:, 0], 0.0)
    assert np.isnan(level[:, 1:]).all()
    assert first_alarm(MINUTES, level, RULE) is None


def test_the_healthy_start_counts_running_time_and_a_least_number_of_records() -> None:
    elapsed = np.array([0.0, 1, 2, 3, 5000, 5001, 5002, 5003])  # three and a half days stopped after four records
    rule = HealthRule(healthy_minutes=14, least_records=1, longest_gap_minutes=10)
    minutes = running_minutes(elapsed, rule)
    np.testing.assert_array_equal(minutes, [0, 1, 2, 3, 13, 14, 15, 16])
    assert healthy(minutes, rule).sum() == 5
    assert healthy(minutes, rule.model_copy(update={"least_records": 7})).sum() == 7


def test_the_warm_up_is_left_out_of_the_healthy_start() -> None:
    rule = HealthRule(skip_minutes=5, healthy_minutes=10, least_records=1)
    np.testing.assert_array_equal(np.flatnonzero(healthy(MINUTES, rule)), np.arange(5, 15))
    assert alarm(steps((5, 0.1), (35, 1.0)), rule) is None
    assert alarm(steps((5, 0.1), (35, 1.0))) == 14, "without that, half the start is the warm-up"


def test_a_level_that_grows_with_the_speed_is_corrected() -> None:
    speed = np.where(MINUTES < 20, 10.0, 40.0)
    rms = (speed / 10)[:, None]
    rule = RULE.model_copy(update={"speed_exponent": 1})
    assert alarm(rms) == 26
    np.testing.assert_allclose(levels(MINUTES, rms, rule, speed), 0.0, atol=1e-12)


def test_a_record_with_an_unknown_speed_has_no_level_if_the_level_depends_on_it() -> None:
    speed = np.full(40, 10.0)
    speed[[11, 30]] = [0.0, NAN]
    rule = RULE.model_copy(update={"speed_exponent": 1})
    level = levels(MINUTES, steps((40, 1.0)), rule, speed)
    np.testing.assert_array_equal(np.flatnonzero(np.isnan(level[:, 0])), [11, 30])


def test_a_rule_that_needs_the_speed_does_not_go_on_without_it() -> None:
    with pytest.raises(UserError, match="the speed is not known"):
        levels(MINUTES, steps((40, 1.0)), RULE.model_copy(update={"speed_exponent": 1}))


@pytest.mark.parametrize(("jump", "stable"), [(1.9, True), (2.1, False)])
def test_a_start_whose_level_moves_more_than_twice_is_not_a_reference(jump: float, stable: bool) -> None:
    level = levels(MINUTES, steps((5, 1.0), (35, jump)), RULE)
    assert stable_start(MINUTES, level, RULE) is stable


def test_one_unstable_sensor_is_enough_and_a_missing_one_does_not_count() -> None:
    quiet, jumps, lost = steps((40, 1.0)), steps((5, 1.0), (35, 3.0)), steps((40, NAN))
    assert stable_start(MINUTES, levels(MINUTES, np.hstack([quiet, lost]), RULE), RULE)
    assert not stable_start(MINUTES, levels(MINUTES, np.hstack([quiet, jumps]), RULE), RULE)


def test_smoothing_only_looks_back() -> None:
    np.testing.assert_array_equal(smooth(np.array([1.0, 9, 2, 3, 8, 4]), 3), [1, 5, 2, 3, 3, 4])
    assert not len(smooth(np.zeros(0), 5))


def test_each_sensor_is_smoothed_with_the_records_in_which_it_worked() -> None:
    values = np.array([[1.0, 5.0], [9.0, NAN], [NAN, NAN], [2.0, 7.0]])
    np.testing.assert_array_equal(smooth_sensors(values, 3), [[1, 5], [5, NAN], [NAN, NAN], [2, 6]])
