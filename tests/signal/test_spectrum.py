"""The order spectrum: a fault is in the same place at any speed, and the amplitude is not there."""

from dataclasses import replace

import numpy as np
import pytest

from neurophm.contracts.arrays import Double
from neurophm.contracts.signals import Signal
from neurophm.signal.spectrum import order_spectrum

RATE = 25_600.0


def ringing(strikes_hz: float, speed_hz: float, seconds: float = 1.28) -> Double:
    """Regular strikes that ring at 4 kHz, with some noise and the unbalance of the shaft."""
    time = np.arange(round(seconds * RATE)) / RATE
    since = np.mod(time, 1 / strikes_hz)
    noise = np.random.default_rng(0).normal(0, 0.05, len(time))
    return np.exp(-1000 * since) * np.sin(2 * np.pi * 4000 * since) + noise + np.sin(2 * np.pi * speed_hz * time)


def signal(*channels: Double, speed_hz: float | None = 35.0) -> Signal:
    names = tuple(f"c{k}" for k in range(len(channels)))
    return Signal(np.stack(channels).astype(np.float32), RATE, names, speed_hz=speed_hz)


@pytest.mark.parametrize("speed", [20.0, 34.4, 60.0])
def test_the_strikes_are_in_the_same_cells_at_any_speed(speed: float) -> None:
    """The shaft turns 1.5 % slower than what the record says."""
    values = order_spectrum(signal(ringing(3.08 * speed, speed), speed_hz=speed / 0.985))
    assert values.shape == (1, 1, 2560)
    assert values.dtype == np.float32
    per_turn = 2560 / 64
    for multiple in (1, 2, 3):
        place = 3.08 * multiple * per_turn
        near = values[0, 0, round(place) - 40 : round(place) + 40]
        assert round(place) - 40 + near.argmax() == pytest.approx(place, abs=1.5)


def test_each_channel_has_an_effective_value_of_one_whatever_its_amplitude() -> None:
    x = ringing(107.8, 35)
    values = order_spectrum(signal(x, 1024 * x))
    np.testing.assert_allclose(np.square(values).mean(axis=-1), 1, rtol=1e-6)
    np.testing.assert_array_equal(values[0], values[1])


def test_the_length_only_changes_the_width_of_the_cells() -> None:
    """The energy of four cells is that of the one that covers them, up to the constant that scales each spectrum."""
    x = signal(ringing(107.8, 35))
    narrow = np.square(order_spectrum(x, 2560)[0, 0], dtype=np.float64).reshape(640, 4).sum(axis=1)
    wide = np.square(order_spectrum(x, 640)[0, 0], dtype=np.float64)
    np.testing.assert_allclose(narrow / narrow.sum(), wide / wide.sum(), rtol=1e-5)


def test_a_record_of_a_few_turns_uses_the_nominal_speed() -> None:
    """Of FEMTO: in 0.1 s each peak covers 0.7 turns, and there are no more details than that in the cells."""
    values = order_spectrum(signal(ringing(107.8, 30, 0.1), speed_hz=30.0))[0, 0]
    assert values.argmax() / 40 == pytest.approx(107.8 / 30, abs=0.2)
    assert np.abs(np.diff(values)).max() < 0.2 * values.max()


def test_a_dead_channel_is_nan_and_does_not_touch_the_others() -> None:
    x = ringing(107.8, 35)
    broken = x.copy()
    broken[1000] = np.inf
    values = order_spectrum(signal(np.full_like(x, 3.0), x, broken))
    assert np.isnan(values[[0, 2]]).all()
    np.testing.assert_array_equal(values[1], order_spectrum(signal(x))[0])
    assert np.isnan(order_spectrum(signal(np.zeros_like(x)))).all()


def test_without_the_speed_there_are_no_orders() -> None:
    with pytest.raises(ValueError, match="need the speed of the shaft"):
        order_spectrum(replace(signal(ringing(107.8, 35)), speed_hz=None))
