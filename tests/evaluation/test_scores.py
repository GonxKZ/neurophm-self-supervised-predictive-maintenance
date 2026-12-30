"""The measures of remaining life, with numbers that can be checked by hand."""

from collections.abc import Callable

import numpy as np
import pytest

from neurophm.contracts.arrays import Double
from neurophm.contracts.life import to_log
from neurophm.contracts.trajectories import Case, Ending, Onsets, Trajectory
from neurophm.evaluation.scores import Tag, life_scores

TAG = Tag(method="toy", seed=3, split="bench/group-1", labels=2, draw=1, setting="noise=10")


def bearing(name: str, minutes: Double, alarm: int | None, *, failed: bool = True) -> Case:
    rows = len(minutes)
    nothing = np.zeros((rows, 0), dtype=np.float32)
    trajectory = Trajectory(name, "a", minutes, np.zeros((rows, 1)), nothing, (), alarm, step_minutes=1.0)
    return Case(trajectory, Ending(float(minutes[-1]), failed), Onsets(None, None))


def answers(predicted: Double) -> Double:
    """What a model gives when its median is `predicted`, in minutes. The other two quantiles must not matter."""
    return np.stack([np.zeros(len(predicted)), to_log(predicted), np.full(len(predicted), 9.0)], axis=1)


def scored(case: Case, predicted: Double) -> dict[str, float]:
    return {m.metric: m.value for m in life_scores(TAG, [case], [answers(predicted)])}


TENS = np.arange(0, 101, 10.0)  # eleven rows; in the last one there is nothing left, and it does not count
REAL = 100 - TENS


def test_a_measure_carries_the_name_of_everything_behind_it() -> None:
    measure = TAG.measure("toy/1", "mae_256", 4)
    assert measure._asdict() == {
        "method": "toy",
        "seed": 3,
        "split": "bench/group-1",
        "bearing": "toy/1",
        "metric": "mae_256",
        "value": 4.0,
        "labels": 2,
        "draw": 1,
        "setting": "noise=10",
    }
    with pytest.raises(ValueError, match="mae_256 of toy/1 is nan"):
        TAG.measure("toy/1", "mae_256", float("nan"))


def test_errors_are_means_over_the_instants_after_the_alarm() -> None:
    # Ten instants with something left; the first three are before the alarm
    errors = np.array([500, 500, 500, 1, 7, 1, 7, 1, 7, 4, 999.0])
    found = scored(bearing("toy/1", TENS, alarm=3), REAL + errors)
    assert found["mae_256"] == pytest.approx(4)
    assert found["mae_all"] == pytest.approx(4)
    assert found["rmse_256"] == pytest.approx(np.sqrt((3 * 1 + 3 * 49 + 16) / 7))
    assert found["instants_256"] == 7


def test_only_the_last_256_minutes_count_in_the_main_error() -> None:
    minutes = np.arange(0, 301, 10.0)  # 300 minutes: 256 or less are left from minute 50 on
    errors = np.where(minutes < 50, 50.0, 5.0)
    found = scored(bearing("toy/1", minutes, alarm=0), 300 - minutes + errors)
    assert found["mae_256"] == pytest.approx(5)
    assert found["rmse_256"] == pytest.approx(5)
    assert found["mae_all"] == pytest.approx((5 * 50 + 25 * 5) / 30)
    assert found["instants_256"] == 25


def test_the_logarithmic_error_is_that_of_the_scale_in_which_the_models_learn() -> None:
    found = scored(bearing("toy/1", TENS, alarm=0), np.expm1(np.log1p(REAL) + 0.3))
    assert found["mae_log_256"] == pytest.approx(0.3)


@pytest.mark.parametrize(
    ("wrong_at", "expected"),
    [(None, 100), (5, 40), (9, 0)],  # exact; out of the band at minute 50, back at 60; out at the end
)
def test_the_horizon_counts_the_last_time_that_the_prediction_enters_the_band(
    wrong_at: int | None, expected: float
) -> None:
    predicted = REAL.copy()
    if wrong_at is not None:
        predicted[wrong_at] += 21  # the band is 20 % of the whole life
    assert scored(bearing("toy/1", TENS, alarm=0), predicted)["horizon"] == expected


@pytest.mark.parametrize("alarm", [0, 5])  # the band depends on the whole life, not on when the alarm fired
def test_a_constant_gets_a_horizon_without_looking_at_any_sensor(alarm: int) -> None:
    assert scored(bearing("toy/1", TENS, alarm), np.full(11, 20.0))["horizon"] == 40


def test_the_edge_of_the_band_is_part_of_it() -> None:
    assert scored(bearing("toy/1", TENS, alarm=0), REAL + 20)["horizon"] == 100


def test_alpha_lambda_looks_half_way_between_the_first_prediction_and_the_end() -> None:
    case = bearing("toy/1", TENS, alarm=2)  # half way between 20 and 100 is minute 60, with 40 left
    assert scored(case, 1.19 * REAL)["alpha_lambda"] == 1
    assert scored(case, 1.21 * REAL)["alpha_lambda"] == 0
    elsewhere = np.where(TENS == 60, 41.0, 1000.0)
    assert scored(case, elsewhere)["alpha_lambda"] == 1


def test_a_bearing_that_gave_no_warning_has_no_error_and_says_so() -> None:
    assert scored(bearing("toy/1", TENS, alarm=None), REAL) == {"instants_256": 0}
    assert scored(bearing("toy/1", TENS, alarm=10), REAL) == {"instants_256": 0}


def test_what_cannot_be_scored_is_an_error() -> None:
    case = bearing("toy/1", TENS, alarm=3)
    silent = answers(REAL)
    silent[5] = np.nan
    with pytest.raises(ValueError, match="toy did not answer in every row of toy/1 after its alarm"):
        life_scores(TAG, [case], [silent])
    with pytest.raises(ValueError, match="toy/1 did not fail"):
        life_scores(TAG, [bearing("toy/1", TENS, alarm=3, failed=False)], [answers(REAL)])
    with pytest.raises(ValueError, match="10 predictions for the 11 rows of toy/1"):
        life_scores(TAG, [case], [answers(REAL[:10])])


def order(lives: list[int], predict: Callable[[int, Double], Double]) -> dict[tuple[str, str], float]:
    """Bearings that last so many minutes after their alarm, which fires in the first row."""
    cases = [bearing(f"toy/{k}", np.arange(life + 1.0), alarm=0) for k, life in enumerate(lives)]
    given = [answers(predict(k, case.trajectory.minutes)) for k, case in enumerate(cases)]
    return {(m.bearing, m.metric): m.value for m in life_scores(TAG, cases, given)}


def test_what_does_not_look_at_the_bearing_does_not_order_them() -> None:
    """Comparing instants of the same bearing, the clock would look like a good model."""
    assert order([10, 20, 30], lambda _, minutes: 100 - minutes)["*", "c_index_alarm"] == 0.5


def test_a_perfect_model_orders_all_and_the_opposite_none() -> None:
    assert order([10, 20, 30], lambda k, minutes: 10.0 * (k + 1) - minutes)["*", "c_index_alarm"] == 1
    assert order([10, 20, 30], lambda k, minutes: 10.0 * (3 - k) + 100 - minutes)["*", "c_index_alarm"] == 0


def test_each_pair_counts_the_share_of_its_instants_that_are_in_order() -> None:
    """Bearings 0 and 1 share four instants, and only in the last one does the model think that 0 will last longer."""

    def predict(k: int, minutes: Double) -> Double:
        return np.where(minutes >= 3, 50.0, 10.0) if k == 0 else np.full(len(minutes), 20.0 + 10 * k)

    found = order([4, 6, 9], predict)
    assert found["toy/0", "pairs_alarm"] == found["toy/1", "pairs_alarm"] == found["toy/2", "pairs_alarm"] == 2
    assert found["toy/0", "ordered_alarm"] == 0.75 + 0.75  # against 1 and against 2
    assert found["toy/1", "ordered_alarm"] == 0.75 + 1
    assert found["*", "c_index_alarm"] == pytest.approx((0.75 + 0.75 + 1) / 3)


def test_bearings_that_last_the_same_are_not_a_pair() -> None:
    found = order([10, 10], lambda k, minutes: 10.0 * k + minutes)
    assert ("*", "c_index_alarm") not in found
    assert ("toy/0", "pairs_alarm") not in found


def test_two_bearings_are_compared_at_the_same_time_and_not_in_the_same_row() -> None:
    whole = bearing("toy/0", np.arange(9.0), alarm=0)
    gap = bearing("toy/1", np.array([0, 1, 5, 6, 7, 8, 9, 10.0]), alarm=0)
    # The second one says 3 at minutes 0 and 1 and then 1. The first one, which lasts less, says 2 until minute 4
    first, second = np.where(whole.trajectory.minutes < 5, 2.0, 0.5), np.where(gap.trajectory.minutes < 5, 3.0, 1.0)
    found = life_scores(TAG, [whole, gap], [answers(first), answers(second)])
    assert {m.value for m in found if m.metric == "c_index_alarm"} == {1.0}


def test_what_is_predicted_before_the_alarm_is_compared_at_the_same_age() -> None:
    short, long = bearing("toy/0", np.arange(51.0), alarm=20), bearing("toy/1", np.arange(101.0), alarm=60)
    right, wrong = np.full(51, 30.0), np.full(101, 80.0)
    right[10:20] = 90  # in ten of the twenty ages that both spend before their alarm, the short one seems the longest
    found = {m.metric: m.value for m in life_scores(TAG, [short, long], [answers(right), answers(wrong)])}
    assert found["c_index_age"] == 0.5
    assert found["c_index_alarm"] == 1
    silent = answers(right)
    silent[:20] = np.nan  # as the models that only answer after the alarm
    metrics = {m.metric for m in life_scores(TAG, [short, long], [silent, answers(wrong)])}
    assert "c_index_alarm" in metrics
    assert "c_index_age" not in metrics
