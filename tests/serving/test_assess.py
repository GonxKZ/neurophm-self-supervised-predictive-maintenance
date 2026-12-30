"""The answer for a history. The model says always the same, so every number can be checked by hand."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from neurophm import __version__
from neurophm.config import read_toml
from neurophm.contracts.assessment import Assessment, QualityReport
from neurophm.contracts.bundle import Domain, LifeMember, LifePart, LinearHead, Manifest, SelfTest
from neurophm.contracts.health import HealthRule, HealthRules
from neurophm.contracts.signals import Quality
from neurophm.contracts.trajectories import History
from neurophm.health.trajectory import present
from neurophm.serving.assess import apply, assess
from neurophm.serving.bundle import Bundle
from support import histories, rules, wearing

START = datetime(2026, 1, 1, tzinfo=UTC)
SHA = "0" * 64


def constant(*minutes: float) -> LinearHead:
    """A head that answers the same whatever the level is."""
    return LinearHead(
        columns=("level",),
        centre=(0.0,),
        scale=(1.0,),
        weights=tuple((0.0,) for _ in minutes),
        bias=tuple(np.log1p(minutes).tolist()),
    )


LIFE = LifePart(
    point=constant(60, 120, 240),  # quantiles 0.1, 0.5 and 0.9
    # The bearing that overestimates the most sends: 90 minutes become (90 + 1) / 1.3 - 1 = 69
    members=tuple(LifeMember(head=constant(90, 1, 1), margins=(float(np.log(m)),)) for m in (1.0, 1.3, 1.1, 0.5)),
    miscoverage=0.2,
    reaction_minutes=30,
)


def model(life: LifePart | None = LIFE, health: HealthRule | None = None, domain: Domain | None = None) -> Bundle:
    manifest = Manifest(
        name="toy",
        version="1.2",
        created_at=START,
        licence="MIT",
        trained_on=(),
        signal_version=SHA,
        health=health or HealthRule(),
        domain=domain or Domain(least_rate_hz=1, least_seconds=1),
        life=life,
        files={},
        self_test=SelfTest(history="", expected=""),
    )
    return Bundle(manifest, Path())


def ask(history: History, bundle: Bundle | None = None, quality: Quality | None = None) -> Assessment:
    times = [START + timedelta(minutes=float(minute)) for minute in history.minutes]
    return assess(
        bundle or model(),
        history,
        installation_id="pump-1",
        acquired_at=times,
        quality=quality or Quality(usable=True),
        signal_sha256=SHA,
    )


WORN = wearing()  # healthy until minute 52; the alarm fires in record 67 and the last one is 99


def test_the_first_minutes_only_teach_what_is_normal() -> None:
    answer = ask(WORN.until(15))
    assert answer.anomaly.status == "learning_baseline"
    assert not answer.anomaly.alarm
    assert answer.remaining_life.status == "learning_baseline"
    assert answer.remaining_life.median_h is None
    assert ask(WORN.until(16)).anomaly.status == "ok"  # fifteen healthy records, and one to judge


@pytest.mark.parametrize("records", [1, 11, 12])
def test_while_the_machine_warms_up_it_is_still_learning(records: int) -> None:
    """The machine of Paderborn does it at another speed, which the model does not have to have seen."""
    protocol = Path(__file__).parents[2] / "protocol"
    rule = read_toml(protocol / "health.toml", HealthRules).of("paderborn-ldm/B01")
    speed = np.where(WORN.minutes < rule.skip_minutes, 12.5, 50.0)  # eleven records before minute 10.5
    seen = Domain(least_rate_hz=1, least_seconds=1, speed_hz=(45, 55))
    answer = ask(replace(WORN, speed_hz=speed).until(records), model(health=rule, domain=seen))
    assert (answer.anomaly.status, answer.anomaly.alarm) == ("learning_baseline", False)
    assert answer.remaining_life.model_dump(exclude_none=True) == {"status": "learning_baseline"}


@pytest.mark.parametrize("lost", ["level", "speed"])
def test_a_start_that_left_no_level_is_no_reference(lost: str) -> None:
    rms, speed = WORN.rms.copy(), np.full(100, 50.0)
    if lost == "level":
        rms[:15] = 0.0  # the sensors were not connected yet
    else:
        speed[:15] = np.nan
    answer = ask(replace(WORN, rms=rms, speed_hz=speed), model(health=HealthRule(speed_exponent=1)))
    assert (answer.anomaly.status, answer.anomaly.alarm) == ("unknown", False)
    assert answer.remaining_life.model_dump(exclude_none=True) == {"status": "unknown"}


def test_a_sensor_without_a_healthy_start_does_not_stand_in_for_the_one_that_had_it() -> None:
    rms = WORN.rms.copy()
    rms[:15, 1] = 0.0
    rms[80:, 0] = np.nan  # the alarm had fired in record 67
    answer = ask(replace(WORN, rms=rms))
    assert (answer.anomaly.status, answer.anomaly.alarm) == ("unknown", True)
    assert answer.remaining_life.status == "unknown"


@settings(deadline=None)
@given(st.data())
def test_every_history_has_an_answer_and_none_is_ok_without_a_level(data: st.DataObject) -> None:
    rule = data.draw(rules())
    past = data.draw(histories(rule))
    past = past.until(data.draw(st.integers(1, len(past.minutes))))
    answer = ask(past, model(health=rule))
    if answer.anomaly.status == "ok":
        last = float(past.minutes[present(past)][-1])
        assert answer.trend[-1].acquired_at == START + timedelta(minutes=last)


def test_without_an_alarm_no_life_is_given() -> None:
    answer = ask(WORN.until(60))
    assert (answer.anomaly.status, answer.anomaly.alarm, answer.anomaly.alarm_since) == ("ok", False, None)
    assert answer.remaining_life.model_dump(exclude_none=True) == {"status": "no_degradation_yet"}
    assert all(point.median_h is None for point in answer.trend)


def test_after_the_alarm_there_is_a_median_and_a_bound_with_its_promise() -> None:
    answer = ask(WORN)
    assert (answer.anomaly.status, answer.anomaly.alarm) == ("ok", True)
    assert answer.anomaly.alarm_since == START + timedelta(minutes=67)
    life = answer.remaining_life
    assert life.status == "ok"
    assert life.median_h == pytest.approx(2)
    assert life.high_h == pytest.approx(4)
    assert life.low_h == pytest.approx(69 / 60)
    assert life.coverage == pytest.approx(0.8)
    assert life.holds_above_h == pytest.approx(0.5)


def test_the_answer_says_what_it_is_about_and_who_gives_it() -> None:
    answer = ask(WORN, quality=Quality(usable=True, issues=("saturated",)))
    assert (answer.installation_id, answer.signal_sha256) == ("pump-1", SHA)
    assert answer.acquired_at == START + timedelta(minutes=99)
    assert answer.quality == QualityReport(usable=True, issues=("saturated",))
    assert answer.versions.model_dump() == {"application": __version__, "model": "toy 1.2", "signal": SHA}


def test_a_model_without_diagnosis_says_so() -> None:
    diagnosis = ask(WORN).diagnosis
    assert (diagnosis.status, diagnosis.reason) == ("unknown", "this model does not diagnose faults")


def test_a_model_without_life_does_not_invent_it() -> None:
    answer = ask(WORN, model(life=None))
    assert answer.anomaly.alarm
    assert answer.remaining_life.model_dump(exclude_none=True) == {"status": "unknown"}


def test_with_too_few_calibration_bearings_there_is_a_median_without_promise() -> None:
    life = ask(WORN, model(LIFE.model_copy(update={"members": LIFE.members[:3]}))).remaining_life
    assert life.median_h == pytest.approx(2)
    assert (life.low_h, life.coverage, life.holds_above_h) == (None, None, None)


def test_the_bound_never_exceeds_the_median() -> None:
    shy = tuple(LifeMember(head=constant(500, 1, 1), margins=(0.0,)) for _ in range(4))
    life = ask(WORN, model(LIFE.model_copy(update={"members": shy}))).remaining_life
    assert life.low_h == life.median_h == pytest.approx(2)


def test_a_bearing_that_starts_moving_has_no_reference() -> None:
    minutes = np.arange(40.0)
    rms = 0.1 * 10 ** np.column_stack([np.minimum(minutes / 20, 1)] * 2)  # ten times more in the first twenty minutes
    unstable = replace(WORN.until(40), rms=rms)
    answer = ask(unstable)
    assert answer.quality.issues == ("unstable_start",)
    assert (answer.anomaly.status, answer.anomaly.alarm) == ("unknown", False)
    assert answer.remaining_life.status == "unknown"


def test_the_trend_has_the_level_over_the_healthy_one_in_each_row() -> None:
    trend = ask(WORN).trend
    assert len(trend) == 100
    assert trend[0].health_index == pytest.approx(1)
    # Median of the last five records: the level of minute 97 in a line that goes from 52 to 100
    assert trend[-1].health_index == pytest.approx(10 ** (45 / 48))
    assert trend[-1].acquired_at == START + timedelta(minutes=99)
    assert [point.median_h is None for point in trend] == [True] * 67 + [False] * 33
    assert trend[70].low_h == pytest.approx(69 / 60)


def test_a_row_of_several_records_has_the_time_of_the_last_one() -> None:
    trend = ask(WORN, model(health=HealthRule(step_minutes=10))).trend
    assert len(trend) == 10
    assert trend[0].acquired_at == START + timedelta(minutes=9)


def test_the_trend_follows_the_worst_sensor_and_forgets_the_lost_ones() -> None:
    rms = WORN.rms.copy()
    rms[:, 1] = 0.1  # the second sensor notices nothing
    rms[80:, 0] = np.nan  # and the first one is lost at minute 80
    trend = ask(replace(WORN, rms=rms)).trend
    assert trend[79].health_index == pytest.approx(10 ** (25 / 48))
    assert trend[80].health_index == pytest.approx(1)


def test_without_any_working_sensor_there_is_nothing_to_say() -> None:
    dark = replace(WORN, rms=np.full_like(WORN.rms, np.nan))
    answer = ask(dark)
    assert (answer.anomaly.status, answer.remaining_life.status, answer.trend) == (
        "learning_baseline",
        "learning_baseline",
        (),
    )


def test_a_speed_that_the_model_has_not_seen_is_out_of_its_domain() -> None:
    bundle = model(domain=Domain(least_rate_hz=1, least_seconds=1, speed_hz=(30, 40)))
    speed = np.full(100, 35.0)
    assert ask(replace(WORN, speed_hz=speed), bundle).remaining_life.status == "ok"
    assert ask(WORN, bundle).remaining_life.status == "ok"  # it is not known, and the rule does not need it
    speed[-1] = 50
    answer = ask(replace(WORN, speed_hz=speed), bundle)
    assert answer.anomaly.status == answer.remaining_life.status == answer.diagnosis.status == "out_of_domain"
    assert answer.remaining_life.median_h is None


def test_a_rule_that_needs_the_speed_does_not_go_on_without_it() -> None:
    bundle = model(health=HealthRule(speed_exponent=2))
    assert ask(WORN, bundle).anomaly.status == "out_of_domain"
    speed = np.full(100, 35.0)
    assert ask(replace(WORN, speed_hz=speed), bundle).anomaly.status == "ok"
    speed[-1] = np.nan
    assert ask(replace(WORN, speed_hz=speed), bundle).anomaly.status == "out_of_domain"


def test_there_is_no_answer_without_records() -> None:
    with pytest.raises(ValueError, match="0 times for 0 records"):
        ask(WORN.until(0))


def test_every_record_needs_its_time() -> None:
    with pytest.raises(ValueError, match="99 times for 100 records"):
        assess(
            model(),
            WORN,
            installation_id="pump-1",
            acquired_at=[START] * 99,
            quality=Quality(usable=True),
            signal_sha256=SHA,
        )


def test_a_head_is_a_weighted_sum_of_its_scaled_columns() -> None:
    head = LinearHead(
        columns=("a", "b"), centre=(1.0, 0.0), scale=(2.0, 1.0), weights=((1.0, 10.0), (0.0, 1.0)), bias=(0.5, 0.0)
    )
    columns = {"b": np.array([0.0, 1.0]), "a": np.array([3.0, 5.0]), "other": np.array([9.0, 9.0])}
    np.testing.assert_array_equal(apply(head, columns), [[1.5, 12.5], [0.0, 1.0]])
    with pytest.raises(ValueError, match="the model needs the column 'b'"):
        apply(head, {"a": columns["a"]})
