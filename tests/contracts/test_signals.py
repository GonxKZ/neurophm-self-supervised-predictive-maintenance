"""One record and the geometry of its bearing."""

import math

import numpy as np
import pytest

from neurophm.contracts.signals import Geometry, Signal


def test_fault_orders_match_the_published_table() -> None:
    """LDK UER204, the bearing of XJTU-SY: eight balls of 7.92 mm on a pitch of 34.55 mm."""
    orders = Geometry(elements=8, diameter=7.92, pitch=34.55).orders()
    assert math.isclose(orders.outer, 3.083, abs_tol=5e-4)
    assert math.isclose(orders.inner, 4.917, abs_tol=5e-4)
    assert math.isclose(orders.ball / 2, 2.067, abs_tol=5e-4)
    assert math.isclose(orders.cage, 0.385, abs_tol=5e-4)


@pytest.mark.parametrize(
    ("shape", "rate", "channels", "message"),
    [
        ((1, 8), 100.0, ("h", "v"), "one row per channel"),
        ((2, 8), 100.0, ("h", "h"), "repeated channel names"),
        ((1, 8), 0.0, ("h",), "invalid sampling rate"),
        ((1, 8), math.nan, ("h",), "invalid sampling rate"),
    ],
)
def test_a_record_that_does_not_fit_together_is_rejected(
    shape: tuple[int, int], rate: float, channels: tuple[str, ...], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        Signal(np.zeros(shape, dtype=np.float32), rate, channels)


def test_the_length_of_a_record_is_measured_in_seconds() -> None:
    assert Signal(np.zeros((2, 2560), dtype=np.float32), 25_600.0, ("h", "v")).seconds == 0.1
