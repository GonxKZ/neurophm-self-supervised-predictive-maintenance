"""The windows that the networks read: the same rate for every machine, and no trace of the amplitude."""

import numpy as np
import pytest

from neurophm.contracts.arrays import Double
from neurophm.contracts.signals import Signal
from neurophm.signal.windows import resample, windows


def tone(hertz: float, rate: float, seconds: float = 0.4, mean: float = 0.0) -> Signal:
    time = np.arange(round(rate * seconds)) / rate
    return Signal((np.sin(2 * np.pi * hertz * time) + mean).astype(np.float32)[None], rate, ("x",), "g", 30.0)


def strength(signal: Signal, hertz: float) -> float:
    """Amplitude of one frequency, without the ends of the record, where a filter has nothing to look at."""
    kept: Double = signal.samples[0, len(signal.samples[0]) // 8 :][: round(signal.rate_hz / 4)].astype(np.float64)
    turn = np.exp(-2j * np.pi * hertz * np.arange(len(kept)) / signal.rate_hz)
    return float(2 * np.abs((kept * turn).mean()))


@pytest.mark.parametrize("rate", [20_000.0, 20_480.0, 25_600.0, 42_000.0, 51_200.0, 64_000.0])
def test_a_tone_is_the_same_tone_at_another_rate(rate: float) -> None:
    """The rates are those of the public datasets."""
    changed = resample(tone(3000, rate), 25_600.0)
    assert changed.rate_hz == 25_600.0
    assert changed.samples.shape == (1, 10_240)
    assert strength(changed, 3000) == pytest.approx(1, abs=0.01)


def test_what_does_not_fit_in_the_new_rate_disappears() -> None:
    """Dropping one sample of every two would turn the tone of 20 kHz into another one of 5.6 kHz."""
    fast = tone(20_000, 51_200.0)
    dropped = Signal(fast.samples[:, ::2], 25_600.0, ("x",))
    assert strength(dropped, 5600) == pytest.approx(1, abs=0.01)
    assert strength(resample(fast, 25_600.0), 5600) < 0.005


def test_the_same_rate_changes_nothing() -> None:
    signal = tone(3000, 25_600.0, mean=5.0)
    np.testing.assert_array_equal(resample(signal, 25_600.0).samples, signal.samples)


def test_changing_the_rate_keeps_the_mean_and_the_rest_of_the_record() -> None:
    changed = resample(tone(100, 51_200.0, mean=5.0), 25_600.0)
    assert changed.samples.mean() == pytest.approx(5, abs=1e-3)
    # The tone goes from 4 to 6. With zeros around the record, its ends would fall to half of that
    assert changed.samples.min() > 3.95
    assert changed.samples.max() < 6.05
    assert (changed.channels, changed.unit, changed.speed_hz) == (("x",), "g", 30.0)


def test_every_window_has_an_effective_value_of_one() -> None:
    noise = np.random.default_rng(0).normal(3, [[0.01], [20.0]], (2, 6000)).astype(np.float32)
    cut = windows(Signal(noise, 25_600.0, ("x", "y")))
    assert cut.shape == (2, 2, 2560)  # the last 880 samples do not fill a window
    assert cut.dtype == np.float32
    np.testing.assert_allclose(np.sqrt((cut.astype(np.float64) ** 2).mean(axis=2)), 1, rtol=1e-6)


def test_the_windows_do_not_depend_on_the_amplitude_nor_on_the_mean() -> None:
    noise = np.random.default_rng(0).normal(0, 1, (1, 5120)).astype(np.float32)
    louder = Signal(8 * noise + 100, 25_600.0, ("x",))
    np.testing.assert_allclose(windows(louder), windows(Signal(noise, 25_600.0, ("x",))), atol=1e-4)


def test_the_windows_follow_one_another() -> None:
    ramp = np.sin(np.arange(1000) / 7).astype(np.float32)[None]
    cut = windows(Signal(ramp, 25_600.0, ("x",)), length=250)
    whole = (ramp - ramp.mean())[0]
    for k in range(4):
        piece = whole[250 * k : 250 * (k + 1)]
        np.testing.assert_allclose(cut[0, k], piece / np.sqrt((piece**2).mean()), rtol=1e-5)


def test_a_record_shorter_than_a_window_has_none() -> None:
    assert windows(tone(100, 25_600.0, seconds=0.05)).shape == (1, 0, 2560)


def test_a_flat_channel_has_no_windows_that_can_be_read() -> None:
    """It has no level to divide by. A row of zeros would look like a real, very quiet bearing."""
    samples = np.stack([np.zeros(2560), np.sin(np.arange(2560))]).astype(np.float32)
    cut = windows(Signal(samples, 25_600.0, ("x", "y")))
    assert np.isnan(cut[0]).all()
    assert np.isfinite(cut[1]).all()
