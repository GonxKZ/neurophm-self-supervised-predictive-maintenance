"""The six columns that say how the level goes."""

import numpy as np

from neurophm.contracts.arrays import Double
from neurophm.contracts.trajectories import Trajectory
from neurophm.health.features import LEVEL_FEATURES, level_features

NAN = float("nan")


def make(minutes: list[float], *sensors: list[float], alarm: int | None = None) -> Trajectory:
    rows = len(minutes)
    level = np.array(sensors, dtype=np.float64).T
    return Trajectory("toy/0", "a", np.array(minutes, float), level, np.zeros((rows, 0), np.float32), (), alarm, 1.0)


def column(trajectory: Trajectory, name: str) -> Double:
    return level_features(trajectory)[:, LEVEL_FEATURES.index(name)]


def test_the_level_is_the_mean_of_the_sensors_and_of_the_last_five_rows() -> None:
    line = make([0, 1, 2, 3, 4, 5], [0, 2, 4, 6, 8, 10], [0, 0, 0, 0, 0, 0])
    np.testing.assert_allclose(column(line, "level"), [0, 0.5, 1, 1.5, 2, 3])


def test_the_slopes_are_per_minute_also_when_a_step_has_no_row() -> None:
    minutes = [0.0, 1, 2, 7, 8, 9, 30, 31]
    line = make(minutes, [0.02 * m for m in minutes])
    for name in ("level_slope_5", "level_slope_10", "level_slope_20"):
        np.testing.assert_allclose(column(line, name), [0.0] + [0.02] * 7)


def test_the_highest_level_never_goes_down() -> None:
    peak = make(list(range(8)), [0, 0, 0, 5, 0, 0, 0, 0])
    np.testing.assert_allclose(column(peak, "level_max"), [0, 0, 0, 1.25, 1.25, 1.25, 1.25, 1.25])


def test_the_time_since_the_alarm_counts_rows_and_is_zero_before() -> None:
    late = make(list(range(5)), [0, 0, 1, 1, 1], alarm=2)
    np.testing.assert_allclose(np.expm1(column(late, "log_rows_since_alarm")), [0, 0, 0, 1, 2])
    never = make(list(range(5)), [0, 0, 1, 1, 1])
    np.testing.assert_array_equal(column(never, "log_rows_since_alarm"), 0)


def test_a_row_without_a_level_does_not_count() -> None:
    """The only sensor that sent something has no healthy start, so nobody knows its level."""
    hole = make(list(range(7)), [0, 1, 3, NAN, 4, 4, 9], [NAN] * 7)
    np.testing.assert_allclose(column(hole, "level"), [0, 1 / 2, 4 / 3, 4 / 3, 8 / 4, 12 / 4, 20 / 4])
    np.testing.assert_allclose(column(hole, "level_max"), [0, 1 / 2, 4 / 3, 4 / 3, 2, 3, 5])
    line = make(list(range(7)), [0, 0.02, 0.04, NAN, 0.08, 0.1, 0.12])
    for name in ("level_slope_5", "level_slope_10", "level_slope_20"):
        np.testing.assert_allclose(column(line, name), [0.0] + [0.02] * 6)


def test_a_trajectory_without_rows_has_no_features() -> None:
    assert level_features(make([0, 1, 2], [0, 0, 0]).until(0)).shape == (0, len(LEVEL_FEATURES))


def test_without_any_level_there_are_no_features() -> None:
    features = level_features(make([0, 1, 2], [NAN, NAN, NAN]))
    assert np.isnan(features[:, 0]).all()
    assert np.isnan(features[:, LEVEL_FEATURES.index("level_max")]).all()
