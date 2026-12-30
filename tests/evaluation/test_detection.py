"""What counts as a false alarm and as a warning, with trials that fit in one line."""

import numpy as np
import pytest

from neurophm.contracts.arrays import Double
from neurophm.contracts.trajectories import Case, Ending, Onsets, Trajectory
from neurophm.evaluation.detection import episodes, trials
from neurophm.evaluation.scores import Tag, detector_scores
from neurophm.evaluation.statistics import rate
from neurophm.evaluation.thresholds import false_alarm_threshold

TAG = Tag(method="toy", seed=0, split="bench/group-1")
NAN = float("nan")


def turning(
    name: str, rows: int, onsets: tuple[int | None, int | None] = (None, None), *, failed: bool = True, step: float = 60
) -> Case:
    """One row an hour, unless `step` says otherwise."""
    nothing = np.zeros((rows, 0), dtype=np.float32)
    minutes = step * np.arange(rows, dtype=np.float64)
    trajectory = Trajectory(name, "a", minutes, np.zeros((rows, 1)), nothing, (), None, step_minutes=step)
    return Case(trajectory, Ending(float(minutes[-1]), failed), Onsets(*onsets))


def scored(cases: list[Case], scores: list[Double], threshold: float = 0.5) -> dict[tuple[str, str], float]:
    return {(m.bearing, m.metric): m.value for m in detector_scores(TAG, cases, scores, threshold)}


def one(case: Case, scores: list[float], threshold: float = 0.5) -> dict[str, float]:
    found = scored([case], [np.array(scores)], threshold)
    return {metric: value for (name, metric), value in found.items() if name != "*"}


def test_two_alarms_with_a_short_pause_between_them_are_one_episode() -> None:
    """A row takes five minutes, so one row without alarm is a pause that joins and two are one that does not."""
    (trial,) = trials([turning("toy/1", 8, step=5)], [np.zeros(8)])
    assert episodes(trial, np.array([0, 1, 1, 0, 1, 0, 0, 1], dtype=np.bool_)) == 2
    assert episodes(trial, np.zeros(8, dtype=np.bool_)) == 0
    (slow,) = trials([turning("toy/1", 4, step=10)], [np.zeros(4)])
    assert episodes(slow, np.array([1, 1, 0, 1], dtype=np.bool_)) == 2  # two rows in a row have no pause


def test_an_alarm_from_before_the_wear_is_false_and_never_a_lead() -> None:
    """It would be worth seven hours of lead, more than the true one."""
    found = one(turning("toy/1", 10, (5, 6)), [NAN, NAN, 1, 0, 0, 0, 0, 1, 1, 1])
    assert found == {
        "healthy_hours": 3,  # rows 2 to 4: the detector was learning in the first two
        "alarm_hours": 1,
        "episodes": 1,
        "undetected": 0,
        "lead_minutes": 120,  # from row 7 to row 9
        "delay_last_exit": 120,
        "delay_two_segments": 60,
    }


def test_a_warning_between_the_two_onsets_is_true_and_comes_before_the_later_one() -> None:
    found = one(turning("toy/1", 10, (8, 4)), [NAN, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    assert (found["episodes"], found["lead_minutes"]) == (0, 240)
    assert (found["delay_last_exit"], found["delay_two_segments"]) == (-180, 60)


def test_without_an_alarm_after_the_wear_there_is_no_lead_and_no_delay() -> None:
    found = one(turning("toy/1", 10, (5, 6)), [NAN, 0, 1, 1, 0, 0, 0, 0, 0, 0])
    assert (found["undetected"], found["lead_minutes"], found["episodes"], found["alarm_hours"]) == (1, 0, 1, 2)
    assert not any(metric.startswith("delay") for metric in found)


def test_an_alarm_that_never_goes_off_is_one_episode_and_all_the_hours() -> None:
    found = one(turning("toy/1", 10, (5, 6)), [NAN, 1, 1, 1, 1, 1, 1, 1, 1, 1])
    assert (found["episodes"], found["alarm_hours"], found["healthy_hours"]) == (1, 4, 4)
    assert found["lead_minutes"] == 240  # since the wear, not since the first alarm


def test_an_onset_inside_the_healthy_start_says_nothing() -> None:
    """As in the first trial of IMS, where the level rises during the first day and never comes back."""
    found = one(turning("toy/1", 10, (1, 6)), [NAN, NAN, 0, 0, 0, 0, 0, 1, 1, 1])
    assert (found["healthy_hours"], found["delay_two_segments"]) == (4, 60)
    assert "delay_last_exit" not in found


def test_the_four_sensors_of_a_shaft_are_one_machine() -> None:
    """Its hours pass once, an alarm in two of them is one, and only the bearing that failed says when it began."""
    cases = [
        turning("ims/3-1", 10, (3, 3), failed=False),
        turning("ims/3-2", 10, (6, 7)),
        turning("ims/3-3", 10, (None, None), failed=False),
        turning("ims/4-1", 10, (4, 4)),
    ]
    quiet, first, second = np.zeros(10), np.zeros(10), np.zeros(10)
    first[[4, 5]], second[[5, 6]] = 1, 1
    found = scored(cases, [first, quiet, second, quiet])
    assert {name for name, _ in found} == {"ims/3", "ims/4", "*"}
    assert found["ims/3", "healthy_hours"] == 6
    assert (found["ims/3", "episodes"], found["ims/3", "alarm_hours"]) == (1, 2)
    assert found["ims/3", "lead_minutes"] == 180  # row 6, by the third sensor
    assert found["ims/4", "undetected"] == 1


def test_a_machine_that_did_not_fail_only_says_how_often_it_was_wrong() -> None:
    found = one(turning("toy/1", 10, (8, 8), failed=False), [NAN, 0, 1, 0, 0, 0, 0, 0, 0, 0])
    assert found == {"healthy_hours": 7, "alarm_hours": 1, "episodes": 1}


def test_the_area_leaves_out_what_is_neither_healthy_nor_worn() -> None:
    """Between the two onsets the scores are the worst possible, and nobody can say that they are wrong."""
    cases = [turning("toy/1", 10, (4, 7)), turning("toy/2", 10, (4, 7))]
    right = np.array([NAN, 0, 0.1, 0.2, 9, 9, 9, 1, 2, 3])
    found = scored(cases, [right, right])
    assert found["*", "positives_worn"] == 0.5
    assert found["*", "pr_auc_worn"] == found["*", "pr_auc_worn_low"] == found["*", "pr_auc_worn_high"] == 1
    assert scored(cases, [right, np.where(np.isnan(right), NAN, -right)])["*", "pr_auc_worn"] < 0.9
    assert ("*", "pr_auc_worn_low") not in scored(cases[:1], [right])  # one machine says nothing about the next


def test_no_false_alarm_is_a_limit_and_not_a_zero() -> None:
    """The healthy hours of the third trial of IMS: the most that nobody could say is one alarm every 331 hours."""
    quiet = one(turning("ims/3-3", 1001, (995, 994)), [NAN, NAN, *[0.0] * 999])
    assert (quiet["episodes"], quiet["healthy_hours"]) == (0, 992)
    assert 1 / rate(quiet["episodes"], quiet["healthy_hours"]).limit == pytest.approx(331, abs=0.5)


def test_scores_that_do_not_match_their_bearing_are_an_error() -> None:
    with pytest.raises(ValueError, match="9 scores for the 10 rows of toy/1"):
        scored([turning("toy/1", 10)], [np.zeros(9)])
    with pytest.raises(ValueError, match="the detector never answers in toy/1"):
        scored([turning("toy/1", 10)], [np.full(10, NAN)])


def spikes(rows: int, heights: dict[int, float]) -> Double:
    scores = np.zeros(rows)
    scores[list(heights)] = list(heights.values())
    return scores


def test_the_threshold_allows_one_false_alarm_a_day() -> None:
    """Two bearings with thirty healthy hours each: two alarms fit in them and three do not."""
    cases = [turning("toy/1", 40, (30, 30)), turning("toy/2", 40, (30, 30))]
    scores = [spikes(40, {5: 10, 20: 8, 35: 99}), spikes(40, {9: 9, 12: 7})]
    threshold = false_alarm_threshold(cases, scores)
    assert threshold == 8  # the ones of 10 and 9 are above it
    assert sum(value for (_, metric), value in scored(cases, scores, threshold).items() if metric == "episodes") == 2
    assert false_alarm_threshold(cases, scores, healthy_hours=20) == 8
    assert false_alarm_threshold(cases, scores, healthy_hours=19) == 7
    assert false_alarm_threshold(cases, scores, healthy_hours=1000) == 10


def test_what_the_detector_says_of_the_worn_bearing_does_not_move_its_threshold() -> None:
    case = turning("toy/1", 40, (30, 34))
    assert false_alarm_threshold([case], [spikes(40, {3: 7, 9: 5, 30: 50, 31: 6, 33: 60})]) == 5


def test_a_detector_that_never_goes_quiet_does_not_pass_for_one_with_few_alarms() -> None:
    """Below 5 its alarm is always on: one single episode per bearing, and not one hour without it."""
    case = turning("toy/1", 100, (90, 90))
    always = np.where(np.arange(100) < 2, 0.0, 5.0)
    assert false_alarm_threshold([case], [always]) == 5


def test_joining_its_false_alarms_does_not_lower_the_threshold() -> None:
    """Below 6 there are three alarms in two days. Below 4 they are a single one that lasts fifteen hours."""
    scores = np.zeros(60)
    scores[10:25] = 4
    scores[[10, 14, 18]] = 6
    assert false_alarm_threshold([turning("toy/1", 60, (52, 52))], [scores]) == 6


def test_without_healthy_hours_there_is_no_threshold() -> None:
    with pytest.raises(ValueError, match="no healthy hour"):
        false_alarm_threshold([turning("toy/1", 10)], [np.zeros(10)])
