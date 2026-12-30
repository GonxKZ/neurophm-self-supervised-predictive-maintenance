"""The measures of remaining life, of its bound and of the faults, with numbers that can be checked by hand."""

import math
from collections.abc import Callable

import numpy as np
import pytest

from neurophm.contracts.arrays import Double
from neurophm.contracts.faults import Records
from neurophm.contracts.life import to_log
from neurophm.contracts.trajectories import Case, Ending, Onsets, Trajectory
from neurophm.evaluation.faults import average_precision
from neurophm.evaluation.scores import Tag, bound_scores, fault_scores, life_scores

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


def test_the_quantiles_say_how_wide_the_answer_is_and_what_it_costs() -> None:
    minutes = np.arange(0, 301, 10.0)
    left = 300 - minutes
    quantiles = np.stack([to_log(left - np.minimum(left, 20)), to_log(left), to_log(left + 30)], axis=1)
    found = {m.metric: m.value for m in life_scores(TAG, [bearing("toy/1", minutes, alarm=0)], [quantiles])}
    near = left[(left > 0) & (left <= 256)]
    assert found["width_256"] == pytest.approx((30 + np.minimum(near, 20)).mean())
    # Two of the three quantiles are off, and each of them on the side where it is ten times cheaper
    short, long = to_log(near) - to_log(near - np.minimum(near, 20)), to_log(near + 30) - to_log(near)
    assert found["quantile_loss_256"] == pytest.approx((0.1 * short + 0.1 * long).mean() / 3)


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


@pytest.mark.parametrize("lives", [[10, 20, 30], [5, 70, 71, 300]])
def test_what_does_not_look_at_the_bearing_does_not_order_them(lives: list[int]) -> None:
    """A constant and a clock. The clock would look like a good model if all the instants were compared together."""
    assert order(lives, lambda _, minutes: np.full(len(minutes), 20.0))["*", "c_index_alarm"] == 0.5
    assert order(lives, lambda _, minutes: 1000 - minutes)["*", "c_index_alarm"] == 0.5

    left = np.concatenate([np.arange(life, 0, -1.0) for life in lives])
    clock = np.concatenate([np.arange(0.0, -life, -1) for life in lives])
    pairs = [(a, b) for a in range(len(left)) for b in range(a) if left[a] != left[b]]
    together = np.mean([np.sign((left[a] - left[b]) * (clock[a] - clock[b])) / 2 + 0.5 for a, b in pairs])
    assert together > 0.6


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


def bound(case: Case, minutes: Double, reaction: float = 30.0) -> dict[str, float]:
    return {m.metric: m.value for m in bound_scores(TAG, [case], [to_log(minutes)], reaction)}


def test_a_bound_is_kept_or_broken_for_the_whole_life_of_a_bearing() -> None:
    """The alarm is at minute 20 and the last 30 minutes are not promised: the instants are 20 to 70, six of them."""
    case = bearing("toy/1", TENS, alarm=2)
    kept = bound(case, REAL / 2)
    assert kept == {"bound_broken": 0, "bound_held": 1, "usable_life": pytest.approx(0.5), "bound_instants": 6}
    once = np.where(TENS == 50, 51.0, REAL / 2)
    assert bound(case, once)["bound_broken"] == 1
    assert bound(case, once)["bound_held"] == pytest.approx(5 / 6)
    late = np.where((TENS < 20) | (TENS > 70), 1000.0, REAL / 2)
    assert bound(case, late) == kept


def test_what_a_bound_leaves_to_use_is_the_median_of_its_share() -> None:
    case = bearing("toy/1", TENS, alarm=2)
    shares = np.array([0, 0, 0.1, 0.2, 0.3, 0.5, 0.6, 5, 0, 0, 0])  # more than what is left is not more to use
    assert bound(case, shares * REAL)["usable_life"] == pytest.approx(0.4)


def test_a_bound_that_promises_nothing_is_never_broken_and_is_worth_nothing() -> None:
    case = bearing("toy/1", TENS, alarm=2)
    (nothing,) = [{m.metric: m.value for m in bound_scores(TAG, [case], [np.full(11, -np.inf)], 30)}]
    assert (nothing["bound_broken"], nothing["usable_life"]) == (0, 0)


def test_the_whole_life_is_the_same_promise_with_no_time_to_react() -> None:
    case = bearing("toy/1", TENS, alarm=2)
    late = np.where(TENS == 90, 11.0, REAL)
    assert bound(case, late)["bound_broken"] == 0
    assert bound(case, late, reaction=0)["bound_broken"] == 1
    assert bound(case, late, reaction=0)["bound_instants"] == 8  # in the last row there is nothing left


def test_a_promise_that_was_never_at_stake_is_not_a_success() -> None:
    assert bound(bearing("toy/1", TENS, alarm=8), REAL) == {"bound_instants": 0}
    assert bound(bearing("toy/1", TENS, alarm=None), np.full(11, np.nan)) == {"bound_instants": 0}


def test_a_bound_has_to_answer_in_every_row_after_the_alarm() -> None:
    with pytest.raises(ValueError, match="toy did not answer in every row of toy/1 after its alarm"):
        bound(bearing("toy/1", TENS, alarm=2), np.where(TENS == 50, np.nan, REAL))


CLASSES = ("healthy", "outer_race", "ball")


def windows_of(rows: list[tuple[str, int, int, list[float]]]) -> tuple[Records, Double]:
    """Bearing, record, real class and the probabilities that a classifier gave to one window."""
    names, records, targets, answers = zip(*rows, strict=True)
    inputs = np.zeros((len(rows), 1), dtype=np.float32)
    return Records(inputs, np.array(targets), np.array(names), np.array(records), CLASSES), np.array(answers)


def faults(rows: list[tuple[str, int, int, list[float]]]) -> dict[tuple[str, str], float]:
    return {(m.bearing, m.metric): m.value for m in fault_scores(TAG, *windows_of(rows))}


def test_the_windows_of_a_record_answer_together() -> None:
    """Two of the three windows say that it is healthy, and the average says that it is not."""
    found = faults(
        [
            ("toy/1", 0, 1, [0.5, 0.4, 0.1]),
            ("toy/1", 0, 1, [0.5, 0.4, 0.1]),
            ("toy/1", 0, 1, [0.0, 1.0, 0.0]),
            ("toy/1", 1, 1, [0.9, 0.1, 0.0]),
            ("toy/2", 0, 0, [0.8, 0.1, 0.1]),
        ]
    )
    counts = {key: value for key, value in found.items() if key[1].startswith("count")}
    assert counts == {
        ("toy/1", "count_outer_race_as_outer_race"): 1,
        ("toy/1", "count_outer_race_as_healthy"): 1,
        ("toy/2", "count_healthy_as_healthy"): 1,
    }
    assert found["toy/1", "log_loss"] == pytest.approx(-(math.log(0.6) + math.log(0.1)) / 2)
    assert found["toy/2", "log_loss"] == pytest.approx(-math.log(0.8))


def test_the_area_of_each_class_is_that_of_its_records_with_an_interval_of_bearings() -> None:
    rng = np.random.default_rng(0)
    rows = [
        (f"toy/{number}", record, number % 2, rng.dirichlet([2, 1 + 2 * (number % 2), 1]).tolist())
        for number in range(8)
        for record in range(12)
    ]
    found = faults(rows)
    real = np.array([target == 1 for _, _, target, _ in rows])
    given = np.array([answer[1] for *_, answer in rows])
    area = found["*", "pr_auc_outer_race"]
    assert area == pytest.approx(average_precision(real, given)[0])
    assert found["*", "pr_auc_outer_race_low"] < area < found["*", "pr_auc_outer_race_high"]
    assert found["*", "positives_outer_race"] == 0.5
    assert found["*", "positives_ball"] == 0  # nothing to find, and therefore no area
    assert ("*", "pr_auc_ball") not in found


def test_being_sure_and_wrong_costs_a_lot_and_not_everything() -> None:
    found = faults([("toy/1", 0, 2, [1.0, 0.0, 0.0])])
    assert found["toy/1", "log_loss"] == pytest.approx(math.log(1e6))


def test_classes_that_cannot_be_compared_are_an_error() -> None:
    test, answers = windows_of([("toy/1", 0, -1, [1.0, 0.0, 0.0])])
    with pytest.raises(ValueError, match="without its real label"):
        fault_scores(TAG, test, answers)
    with pytest.raises(ValueError, match="2 answers for 1 rows"):
        fault_scores(TAG, test, np.zeros((2, 3)))
