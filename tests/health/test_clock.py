"""Running time: a machine that is stopped does not wear."""

import numpy as np

from neurophm.contracts.health import HealthRule
from neurophm.health.clock import running_minutes


def test_a_stop_adds_only_the_longest_gap() -> None:
    elapsed = np.array([3.0, 13.0, 500.0, 510.0])
    np.testing.assert_array_equal(running_minutes(elapsed, HealthRule()), [0.0, 10.0, 20.0, 30.0])


def test_without_records_there_is_no_time() -> None:
    assert not len(running_minutes(np.zeros(0), HealthRule()))
