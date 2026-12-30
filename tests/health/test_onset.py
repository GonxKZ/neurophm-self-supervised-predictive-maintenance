"""The start of the wear, seen from the end. It only makes labels and scores."""

from dataclasses import replace

import numpy as np
import pytest

from neurophm.contracts.health import HealthRule
from neurophm.health.onset import find_onsets
from neurophm.health.trajectory import build_trajectory
from support import wearing

RULE = HealthRule()


def test_both_definitions_find_where_a_clear_wear_starts() -> None:
    onsets = find_onsets(wearing(life=200, start=120), RULE)
    assert onsets.last_exit is not None
    assert onsets.two_segments is not None
    # The level has to leave a band of three times 0.02, which takes five minutes at this slope, and the median of
    # five adds two more
    assert onsets.last_exit == 127
    assert abs(onsets.two_segments - 120) <= 1


def test_a_bearing_that_never_leaves_its_level_has_no_exit() -> None:
    assert find_onsets(wearing(life=200, start=120).until(100), RULE).last_exit is None


def test_the_onset_is_a_row_of_the_trajectory_made_with_the_same_rule() -> None:
    past = wearing(life=1200, start=120, every=1 / 6)
    rows = build_trajectory(past, RULE)
    onsets = find_onsets(past, RULE)
    assert onsets.last_exit is not None
    assert 120 <= rows.minutes[onsets.last_exit] <= 126


def test_a_life_that_is_too_short_has_no_cut() -> None:
    assert find_onsets(wearing().until(9), RULE).two_segments is None


def test_a_lost_sensor_does_not_move_the_onset() -> None:
    past = wearing(life=200, start=120)
    whole = find_onsets(past, RULE)
    past.rms[90:, 1] = np.nan
    assert find_onsets(past, RULE).last_exit == whole.last_exit


@pytest.mark.parametrize("lost", ["level", "speed"])
def test_records_without_a_level_do_not_move_the_onset(lost: str) -> None:
    """All their sensors read zero, or nobody knows their speed and the rule needs it."""
    rule = HealthRule(speed_exponent=1)
    past, speed = wearing(life=200, start=120), np.full(200, 35.0)
    whole = find_onsets(replace(past, speed_hz=speed), rule)
    unknown = [30, 60, 61, 62, 63, 150]
    if lost == "level":
        past.rms[unknown] = 0.0
    else:
        speed[unknown] = np.nan
    assert find_onsets(replace(past, speed_hz=speed), rule) == whole


def test_a_life_with_too_few_known_levels_has_no_cut() -> None:
    past = wearing(life=12, start=6)
    assert find_onsets(past, HealthRule(least_records=1)).two_segments is not None
    past.rms[[1, 3, 8]] = 0.0
    assert find_onsets(past, HealthRule(least_records=1)).two_segments is None
