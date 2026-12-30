"""The checks: each problem is found, a good record has none, and nothing touches the signal."""

import numpy as np
import pytest

from neurophm.contracts.arrays import Double
from neurophm.contracts.signals import Issue, Signal
from neurophm.signal.quality import check, standard

RATE = 25_600.0


def noise(seed: int = 0, length: int = 25_600) -> Double:
    return np.random.default_rng(seed).normal(0, 0.1, length)


def ringing(length: int = 25_600) -> Double:
    """Twenty strikes a second, each one ten times higher than the noise."""
    since = np.mod(np.arange(length) / RATE, 1 / 20)
    return noise(length=length) + np.exp(-1000 * since) * np.sin(2 * np.pi * 4000 * since)


def signal(*channels: Double, rate_hz: float = RATE) -> Signal:
    return Signal(np.stack(channels).astype(np.float32), rate_hz, tuple(f"c{k}" for k in range(len(channels))))


GOOD = {
    "noise": noise(),
    "with an offset": 9.8 + noise(),
    "strikes": ringing(),
    "a tone in steps": np.round(300 * np.sin(np.arange(25_600) / 7)) / 2048,
    "few steps": np.round(noise() * 100) / 100,
}


@pytest.mark.parametrize("x", GOOD.values(), ids=GOOD)
def test_a_good_record_has_nothing_to_say(x: Double) -> None:
    quality = check(signal(noise(1), x))
    assert quality.usable
    assert quality.issues == ()


def with_value(value: float) -> Double:
    x = noise(2)
    x[1234] = value
    return x


BROKEN: dict[str, tuple[Double, Issue, bool]] = {
    "not a number": (with_value(np.nan), "non_finite", False),
    "infinite": (with_value(np.inf), "non_finite", False),
    "zero": (np.zeros(25_600), "flat_channel", False),
    "constant": (np.full(25_600, 9.8), "flat_channel", False),
    "last digit": (0.0024 * np.round(noise(3) * 10), "flat_channel", False),
    "clipped above": (np.minimum(noise(2), 0.35), "saturated", True),
    "clipped below": (np.maximum(noise(2), -0.35), "saturated", True),
    "spike": (with_value(1.5), "isolated_peaks", True),
    "spike down": (with_value(-1.5), "isolated_peaks", True),
}


@pytest.mark.parametrize(("x", "issue", "usable"), BROKEN.values(), ids=BROKEN)
def test_one_bad_channel_is_enough(x: Double, issue: Issue, usable: bool) -> None:
    quality = check(signal(noise(1), x))
    assert quality.issues == (issue,)
    assert quality.usable == usable


def test_the_limit_of_the_sensor_is_a_value_that_appears_three_times_as_often_as_the_next() -> None:
    x = noise(2)
    order = np.argsort(x)
    x[order[-2:]] = x[order[-1]]
    assert check(signal(x)).issues == ()
    x[order[-3:]] = x[order[-1]]
    assert check(signal(x)).issues == ("saturated",)


def test_a_spike_at_either_end_is_also_seen() -> None:
    for place in (0, -1):
        x = noise(2)
        x[place] = 1.5
        assert check(signal(x)).issues == ("isolated_peaks",)


@pytest.mark.parametrize(
    ("samples", "rate_hz", "short"),
    [
        (2560, 25_600.0, False),
        (2559, 25_600.0, True),
        (4000, 51_200.0, True),
        (5120, 51_200.0, False),
        (2000, 1000.0, True),
    ],
)
def test_a_record_is_short_if_it_lacks_samples_or_time(samples: int, rate_hz: float, short: bool) -> None:
    quality = check(signal(noise(length=samples), rate_hz=rate_hz))
    assert quality.issues == (("short",) if short else ())
    assert quality.usable != short


def test_every_problem_is_said_at_once() -> None:
    quality = check(signal(np.zeros(100), with_value(np.nan)[1200:1300], np.minimum(noise(length=100), 0.05)))
    assert quality.issues == ("non_finite", "flat_channel", "short", "saturated")
    assert not quality.usable


def test_the_signal_is_never_changed() -> None:
    for x, _, _ in BROKEN.values():
        record = signal(noise(1), x)
        before = record.samples.copy()
        record.samples.flags.writeable = False  # writing on it would be an error
        check(record)
        np.testing.assert_array_equal(record.samples, before)


def test_only_the_channels_that_can_be_measured_are_put_on_the_same_scale() -> None:
    x, alive = standard(signal(np.zeros(25_600), 5 + noise(), with_value(np.inf)))
    assert alive.tolist() == [False, True, False]
    assert x.shape == (1, 25_600)
    assert x.dtype == np.float32
    assert x.mean(dtype=np.float64) == pytest.approx(0, abs=1e-6)
    assert x.std(dtype=np.float64) == pytest.approx(1, rel=1e-6)
    nothing, none = standard(signal(np.zeros(25_600)))
    assert nothing.shape == (0, 25_600)
    assert not none.any()


def test_a_record_without_samples_is_a_bad_record_and_not_an_error() -> None:
    quality = check(Signal(np.zeros((2, 0), dtype=np.float32), RATE, ("a", "b")))
    assert quality.issues == ("flat_channel", "short")
