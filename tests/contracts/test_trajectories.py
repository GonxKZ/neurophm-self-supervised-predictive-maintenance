"""The history of a bearing: what does not fit together never reaches a model."""

from dataclasses import replace

import numpy as np
import pytest

from support import case, wearing


def test_a_repeated_record_is_rejected() -> None:
    past = wearing()
    minutes = past.minutes.copy()
    minutes[40] = minutes[39]
    with pytest.raises(ValueError, match=r"toy/0: the minutes of its records do not grow: 39\.0 and then 39\.0"):
        replace(past, minutes=minutes)


def test_records_out_of_order_are_rejected() -> None:
    past = wearing()
    with pytest.raises(ValueError, match="do not grow"):
        replace(past, minutes=past.minutes[::-1])


def test_a_time_that_is_not_a_number_is_rejected() -> None:
    past = wearing()
    minutes = past.minutes.copy()
    minutes[-1] = np.nan
    with pytest.raises(ValueError, match="do not grow"):
        replace(past, minutes=minutes)


@pytest.mark.parametrize(
    "wrong",
    [
        {"rms": np.ones((99, 2))},
        {"rms": np.ones(100)},
        {"inputs": np.ones((100, 3), dtype=np.float32)},
        {"names": ("h",)},
        {"speed_hz": np.ones(99)},
    ],
)
def test_columns_of_another_length_are_rejected(wrong: dict[str, object]) -> None:
    with pytest.raises(ValueError, match=r"toy/0: the \w+ do not match"):
        replace(wearing(), **wrong)


def test_the_past_of_a_history_keeps_every_column_of_its_records() -> None:
    whole = replace(wearing(), speed_hz=np.arange(100.0))
    past = whole.until(3)
    for kept, column in ((past.minutes, whole.minutes), (past.rms, whole.rms), (past.inputs, whole.inputs)):
        np.testing.assert_array_equal(kept, column[:3])
    np.testing.assert_array_equal(past.speed_hz, [0, 1, 2])
    assert wearing().until(3).speed_hz is None


def test_the_past_of_a_trajectory_does_not_know_about_a_later_alarm() -> None:
    whole = case().trajectory
    assert whole.alarm is not None
    assert whole.until(whole.alarm).alarm is None
    assert whole.until(whole.alarm + 1).alarm == whole.alarm
    assert len(whole.until(10).minutes) == len(whole.until(10).inputs) == 10


def test_a_bearing_that_did_not_fail_only_says_that_it_would_have_lasted_longer() -> None:
    whole = case(life=80)
    np.testing.assert_array_equal(whole.ending.remaining(np.array([0.0, 79.0])), [79.0, 0.0])
