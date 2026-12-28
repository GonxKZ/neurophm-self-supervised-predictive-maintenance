"""Nothing that was already answered changes when the records that came later are taken away.

A model trained with rows that had seen the future would look good and be useless. The property is checked with random
histories: stops, sensors that fail for a while or for good, values that could not be computed, steps without records
and starts that are not stable.
"""

from collections.abc import Callable

import numpy as np
import pytest
from hypothesis import Phase, assume, given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays
from numpy.lib.stride_tricks import sliding_window_view

from neurophm.contracts.arrays import Double
from neurophm.contracts.health import HealthRule
from neurophm.contracts.trajectories import History
from neurophm.health import alarm
from neurophm.health.clock import running_minutes
from neurophm.health.features import level_features
from neurophm.health.trajectory import build_trajectory, level_of, present, rows_of
from neurophm.life.rms_line import Line
from support import first

NAN = float("nan")
LINE = Line(slope=-2.0, offset=5.0, deviation=0.4)


@st.composite
def rules(draw: st.DrawFn) -> HealthRule:
    return HealthRule(
        skip_minutes=draw(st.sampled_from([0.0, 0.0, 3.0])),
        healthy_minutes=draw(st.sampled_from([1.0, 5.0, 15.0])),
        least_records=draw(st.integers(1, 8)),
        smoothing=draw(st.sampled_from([1, 3, 5])),
        consecutive=draw(st.sampled_from([1, 2, 5])),
        step_minutes=draw(st.sampled_from([0.5, 1.0, 4.0])),
        speed_exponent=draw(st.sampled_from([0.0, 1.0])),
    )


@st.composite
def histories(draw: st.DrawFn, rule: HealthRule) -> History:
    records, sensors = draw(st.integers(12, 50)), draw(st.integers(1, 3))
    gaps = draw(arrays(np.float64, records, elements=st.sampled_from([1 / 6, 0.5, 1.0, 3.0, 9000.0])))
    steps = draw(arrays(np.float64, (records, sensors), elements=st.sampled_from([-0.2, -0.05, 0.0, 0.05, 0.3])))
    rms = 10 ** np.cumsum(steps, axis=0)
    rms[draw(arrays(np.bool_, (records, sensors), elements=st.just(value=True), fill=st.just(value=False)))] = NAN
    values = st.sampled_from([-1.5, 0.0, 0.25, 2.0, NAN])
    return History(
        "random/0",
        "",
        running_minutes(np.cumsum(gaps), rule),
        rms,
        draw(arrays(np.float32, (records, 2), elements=values)),
        ("a", "b"),
        draw(arrays(np.float64, records, elements=st.sampled_from([10.0, 20.0, 40.0]))),
    )


def fired(past: History, rule: HealthRule) -> int | None:
    return alarm.first_alarm(*level_of(past, rule), rule)


def compare_alarm(past: History, rule: HealthRule, start: int) -> None:
    """Fails if at some moment the alarm said something else than what the whole history says about that moment."""
    later = fired(past, rule)
    for records in range(start, len(past.minutes) + 1):
        early = first(past, records)
        assert fired(early, rule) == (later if later is not None and later < present(early).sum() else None)


def compare_rows(past: History, rule: HealthRule, records: int) -> None:
    """The same with the rows after so many records, what is computed from them and what the line answers."""
    rows = rows_of(past.minutes[present(past)], rule)
    seen = int(present(first(past, records)).sum())
    # The last row may still be waiting for records of its own step
    complete = int(rows[seen - 1]) + (seen == len(rows) or rows[seen] > rows[seen - 1])
    now, then = (build_trajectory(h, rule).until(complete) for h in (first(past, records), past))
    np.testing.assert_array_equal(now.minutes, then.minutes)
    np.testing.assert_array_equal(now.level, then.level)
    np.testing.assert_array_equal(now.inputs, then.inputs)
    np.testing.assert_allclose(level_features(now), level_features(then), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(LINE.predict(now), LINE.predict(then), rtol=1e-12)


def future_changes_nothing(examples: int, phases: tuple[Phase, ...] = tuple(Phase)) -> Callable[[], None]:
    @settings(max_examples=examples, phases=phases, deadline=None)
    @given(st.data())
    def holds(data: st.DataObject) -> None:
        rule = data.draw(rules())
        past = data.draw(histories(rule))
        counted = np.flatnonzero(present(past))
        assume(len(counted))
        start = np.flatnonzero(alarm.healthy(past.minutes[counted], rule))
        # Until the healthy start is over there is no reference: the service answers that it is still learning it
        assume(len(start) and start[-1] < len(counted) - 1)
        over = int(counted[start[-1]]) + 2
        compare_alarm(past, rule, over)
        compare_rows(past, rule, data.draw(st.integers(over, len(past.minutes))))

    return holds


def test_the_future_changes_nothing() -> None:
    future_changes_nothing(100)()


def test_a_centred_median_would_be_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    def centred(values: Double, length: int) -> Double:
        if not len(values):
            return values
        half = np.full(length // 2, np.nan)
        return np.nanmedian(sliding_window_view(np.concatenate([half, values, half]), length), axis=1)

    monkeypatch.setattr(alarm, "smooth", centred)
    with pytest.raises(AssertionError):
        future_changes_nothing(100, phases=(Phase.generate,))()  # any counterexample will do, not the smallest
