"""From the tables of a dataset to the histories and cases that the models learn from."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from neurophm.config import UserError
from neurophm.contracts.health import HealthRule, HealthRules
from neurophm.contracts.trajectories import Case, Ending
from neurophm.datasets._cases import make_cases, make_history
from neurophm.datasets._features import Features, write_features
from neurophm.datasets._store import Store
from support import ROW, life, store_of, values_of, wearing

NAN = float("nan")


def three_records(folder: Path) -> tuple[Store, Features]:
    """In the second record the horizontal sensor did not work."""
    rows = [
        replace(ROW, index=0, row=0, minute=0.0, speed_hz=30.0),
        replace(ROW, index=1, row=1, minute=2.0, columns=(1,), channels=("v",)),
        replace(ROW, index=4, row=2, minute=5.0, speed_hz=31.0),
    ]
    store = store_of(folder, {"1": rows})
    values = {
        (0, "h"): {"rms": 1.0, "a": 10.0, "b": 1.0},
        (0, "v"): {"rms": 2.0, "a": 20.0, "b": NAN},
        (1, "v"): {"rms": 4.0, "a": 30.0, "b": NAN},
        (4, "h"): {"rms": 5.0, "a": 40.0, "b": 2.0},
        (4, "v"): {"rms": 6.0, "a": 60.0, "b": 4.0},
    }
    return store, write_features(store, "indicators", values_of(store, values), {})


def test_a_history_has_the_level_of_each_sensor_and_the_mean_of_the_ones_that_worked(tmp_path: Path) -> None:
    history = make_history(*_with(three_records(tmp_path)))
    np.testing.assert_array_equal(history.minutes, [0, 2, 5])
    np.testing.assert_array_equal(history.rms, [[1, 2], [NAN, 4], [5, 6]])
    np.testing.assert_array_equal(history.inputs, [[15, 1], [30, NAN], [50, 3]])
    np.testing.assert_array_equal(history.speed_hz, [30, NAN, 31])
    assert (history.bearing, history.condition, history.names) == ("toy/1", "slow", ("a", "b"))
    assert history.inputs.dtype == np.float32


def _with(made: tuple[Store, Features]) -> tuple[Store, str, Features]:
    return made[0], "toy/1", made[1]


def test_a_sensor_can_be_taken_away(tmp_path: Path) -> None:
    store, indicators = three_records(tmp_path)
    history = make_history(store, "toy/1", indicators, channels=["h"])
    np.testing.assert_array_equal(history.rms, [[1], [NAN], [5]])
    np.testing.assert_array_equal(history.inputs, [[10, 1], [NAN, NAN], [40, 2]])
    with pytest.raises(UserError, match="toy/1 has no channel 'z'; it has h, v"):
        make_history(store, "toy/1", indicators, channels=["h", "z"])


def test_the_columns_of_another_table_come_after_those_of_the_first(tmp_path: Path) -> None:
    store, indicators = three_records(tmp_path)
    more = {key: {"v000": float(key[0])} for key in ((0, "h"), (0, "v"), (1, "v"), (4, "h"), (4, "v"))}
    latent = write_features(store, "latent", values_of(store, more), {})
    history = make_history(store, "toy/1", indicators, latent)
    assert history.names == ("a", "b", "v000")
    np.testing.assert_array_equal(history.inputs[:, 2], [0, 1, 4])
    with pytest.raises(ValueError, match="the same column twice"):
        make_history(store, "toy/1", indicators, indicators)


def test_records_that_are_not_valid_do_not_count(tmp_path: Path) -> None:
    rows = life("1", 3)
    store = store_of(tmp_path, {"1": [rows[0], replace(rows[1], valid=False, reason="stopped"), rows[2]]})
    table = values_of(store, {(k, c): {"rms": 1.0 + k} for k in range(3) for c in "hv"})
    history = make_history(store, "toy/1", write_features(store, "indicators", table, {}))
    np.testing.assert_array_equal(history.minutes, [0, 2])
    np.testing.assert_array_equal(history.rms, [[1, 1], [3, 3]])
    assert history.inputs.shape == (2, 0)  # this table only has the level
    assert history.speed_hz is None


def test_a_bearing_without_records_is_an_error(tmp_path: Path) -> None:
    store, indicators = three_records(tmp_path)
    with pytest.raises(UserError, match="toy has no valid record of 'toy/7'"):
        make_history(store, "toy/7", indicators)


def worn(folder: Path, *, failed: bool = True) -> tuple[Store, Features]:
    """Two bearings with the level of `support.wearing`: healthy until minute 52, and stopped at 99."""
    level = wearing().rms[:, 0]
    store = store_of(folder, {name: life(name, 100, failed=failed) for name in ("1", "2")})
    table = values_of(store, {(k, c): {"rms": level[k], "x": float(k)} for k in range(100) for c in "hv"})
    return store, write_features(store, "indicators", table, {})


RULES = HealthRules(version=1)


def test_a_case_ends_with_the_last_record_of_its_bearing(tmp_path: Path) -> None:
    store, indicators = worn(tmp_path)
    both = make_cases(store, ["toy/2", "toy/1"], RULES, indicators)
    assert [case.trajectory.bearing for case in both] == ["toy/2", "toy/1"]
    assert both[0].ending == Ending(99.0, failed=True)
    assert both[0].trajectory.alarm is not None
    assert both[0].onsets.two_segments == 52  # where the straight line starts, still at zero
    np.testing.assert_array_equal(both[0].trajectory.inputs[:, 0], np.arange(100) - 7)  # 7 is the healthy mean
    assert make_cases(store, ["toy/1"], RULES, indicators, relative=False)[0].trajectory.inputs[5, 0] == 5


def test_a_bearing_that_was_stopped_before_failing_says_so(tmp_path: Path) -> None:
    case = make_cases(*_named(worn(tmp_path, failed=False)))[0]
    assert case.ending == Ending(99.0, failed=False)


def _named(made: tuple[Store, Features]) -> tuple[Store, list[str], HealthRules, Features]:
    return made[0], ["toy/1"], RULES, made[1]


def test_a_hidden_ending_leaves_no_trace_of_what_came_later(tmp_path: Path) -> None:
    store, indicators = worn(tmp_path)
    whole, cut = make_cases(store, ["toy/1", "toy/2"], RULES, indicators, cuts={"toy/2": 0.5})
    assert cut.ending == Ending(49.0, failed=False)  # half of 99 minutes is 49.5
    _same_trajectory(cut, whole, 50)
    assert cut.trajectory.alarm is None
    assert cut.onsets.last_exit is None  # nothing had started yet
    assert whole.ending.failed


def _same_trajectory(cut: Case, whole: Case, rows: int) -> None:
    before = whole.trajectory.until(rows)
    np.testing.assert_array_equal(cut.trajectory.minutes, before.minutes)
    np.testing.assert_array_equal(cut.trajectory.level, before.level)
    np.testing.assert_array_equal(cut.trajectory.inputs, before.inputs)


def test_each_bearing_follows_its_own_rule(tmp_path: Path) -> None:
    store, indicators = worn(tmp_path)
    rules = HealthRules(version=1, exceptions={"toy/2": HealthRule(step_minutes=10)})
    usual, slow = make_cases(store, ["toy/1", "toy/2"], rules, indicators)
    assert (len(usual.trajectory.minutes), len(slow.trajectory.minutes)) == (100, 10)


def test_recordings_that_are_not_a_life_have_no_ending(tmp_path: Path) -> None:
    store, indicators = three_records(tmp_path)
    with pytest.raises(UserError, match="toy/1 was not followed until it stopped"):
        make_cases(store, ["toy/1"], RULES, indicators)
