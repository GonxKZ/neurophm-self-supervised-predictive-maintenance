"""From records to rows: one row per step, measured against the healthy start of the same bearing."""

from dataclasses import replace

import numpy as np
import pytest

from neurophm.config import UserError
from neurophm.contracts.health import HealthRule
from neurophm.contracts.trajectories import History
from neurophm.health.trajectory import build_trajectory
from support import wearing

RULE = HealthRule(healthy_minutes=10, least_records=10)
NAN = float("nan")


def flat(minutes: list[float], rms: list[float] | None = None) -> History:
    """One sensor, and one input column that says which record it is."""
    level = np.array(rms or [1.0] * len(minutes))[:, None]
    order = np.arange(len(minutes), dtype=np.float32)[:, None]
    return History("toy/0", "a", np.array(minutes), level, order, ("order",))


def test_a_row_is_the_mean_of_its_records_with_the_minute_of_the_last_one() -> None:
    past = wearing(life=60, start=5, every=1 / 6)
    rows = build_trajectory(past, HealthRule(healthy_minutes=2), relative=False)
    np.testing.assert_allclose(rows.minutes, np.arange(10) + 5 / 6)
    np.testing.assert_allclose(rows.inputs, past.inputs.reshape(10, 6, 2).mean(axis=1), rtol=1e-6)
    assert rows.names == ("h", "v")


def test_a_step_without_records_has_no_row() -> None:
    rows = build_trajectory(flat([0, 1, 2, 7, 8]), RULE, relative=False)
    np.testing.assert_array_equal(rows.minutes, [0, 1, 2, 7, 8])
    np.testing.assert_array_equal(rows.inputs[:, 0], [0, 1, 2, 3, 4])


def test_a_record_that_is_slightly_early_belongs_to_its_own_step() -> None:
    rows = build_trajectory(flat([0, 0.97, 1.98, 2.9]), RULE, relative=False)
    np.testing.assert_array_equal(rows.inputs[:, 0], [0, 1, 2.5])  # 2.9 is a tenth of a step early: still the third


def test_a_record_without_a_working_sensor_does_not_count() -> None:
    past = wearing()
    rms = past.rms.copy()
    rms[[3, 30, 31, 80]] = NAN
    kept = np.isfinite(rms).any(axis=1)
    seen = build_trajectory(replace(past, rms=rms), RULE)
    alone = build_trajectory(
        replace(past, minutes=past.minutes[kept], rms=past.rms[kept], inputs=past.inputs[kept]), RULE
    )
    assert len(seen.minutes) == 96
    np.testing.assert_array_equal(seen.inputs, alone.inputs)
    assert seen.alarm == alone.alarm is not None


def test_a_bearing_whose_sensors_never_worked_is_rejected() -> None:
    with pytest.raises(UserError, match="toy/0: no record has a working sensor"):
        build_trajectory(flat([0, 1], [NAN, NAN]), RULE)


@pytest.mark.parametrize("relative", [True, False])
def test_a_bearing_that_is_still_warming_up_has_no_trajectory(relative: bool) -> None:
    rule = HealthRule(skip_minutes=2)
    assert len(build_trajectory(flat([0, 1, 2]), rule, relative=relative).minutes) == 3
    with pytest.raises(UserError, match=r"toy/0: every record is in the 2\.0 minutes that the rule skips"):
        build_trajectory(flat([0, 1]), rule, relative=relative)


def test_inputs_are_measured_against_the_healthy_start() -> None:
    past = wearing()
    shifted = replace(past, inputs=past.inputs + np.array([3.0, -7.0], dtype=np.float32))
    rows = build_trajectory(shifted, RULE)
    np.testing.assert_allclose(rows.inputs, build_trajectory(past, RULE).inputs, atol=1e-6)
    np.testing.assert_allclose(rows.inputs[:10], 0.0, atol=1e-6)


def test_a_value_that_could_not_be_computed_does_not_spoil_its_row() -> None:
    past = wearing(life=60, start=5, every=1 / 6)
    inputs = past.inputs.copy()
    inputs[7, 0] = NAN
    inputs[12:18, 0] = NAN  # nothing in the third row
    rows = build_trajectory(replace(past, inputs=inputs), HealthRule(healthy_minutes=2), relative=False)
    np.testing.assert_allclose(rows.inputs[1, 0], np.delete(past.inputs[6:12, 0], 1).mean(), rtol=1e-6)
    np.testing.assert_array_equal(np.isnan(rows.inputs[:, 0]), np.arange(10) == 2)


def test_the_alarm_is_the_row_of_the_record_that_fires_it() -> None:
    past = flat([k / 4 for k in range(200)], [1.0] * 100 + [2.0] * 100)
    rows = build_trajectory(past, RULE)
    # Record 102 is the third loud one and 106 the fifth above the threshold: minute 26.5
    assert rows.alarm == 26
