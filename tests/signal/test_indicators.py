"""The indicators: what each one says about a signal that is known, and what must not change them."""

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from neurophm.contracts.arrays import Double, Single
from neurophm.contracts.datasets import RecordRow
from neurophm.contracts.signals import Geometry, Indicators, Signal
from neurophm.datasets._store import Matrix
from neurophm.datasets.synthetic import Params, Synthetic
from neurophm.signal.indicators import indicators

RATE = 25_600.0
XJTU = Geometry(elements=8, diameter=7.92, pitch=34.55)


def signal(*channels: Double, rate_hz: float = RATE, speed_hz: float | None = 35.0) -> Signal:
    names = tuple(f"c{k}" for k in range(len(channels)))
    return Signal(np.stack(channels).astype(np.float32), rate_hz, names, speed_hz=speed_hz)


def noise(seed: int = 0, length: int = 32_768) -> Double:
    return np.random.default_rng(seed).normal(0, 1, length)


def tone(hertz: float, length: int = 32_768, rate_hz: float = RATE) -> Double:
    return np.sin(2 * np.pi * hertz * np.arange(length) / rate_hz)


def column(found: Indicators, name: str) -> Double:
    return found.values[:, found.names.index(name)]


def test_there_is_a_row_for_each_channel_and_the_entropy_only_if_it_is_asked_for() -> None:
    x = signal(noise(0), noise(1))
    plain, whole = indicators(x, XJTU), indicators(x, XJTU, entropy=True)
    assert plain.values.shape == (2, len(plain.names))
    assert plain.values.dtype == np.float64
    assert whole.names == (*plain.names, "entropy_1", "entropy_2", "entropy_3", "entropy_4", "entropy_5")
    np.testing.assert_array_equal(whole.values[:, : len(plain.names)], plain.values)
    assert np.isfinite(whole.values).all()


def test_noise_has_the_values_of_a_normal_distribution() -> None:
    found = indicators(signal(3 * noise() + 7))
    assert column(found, "rms")[0] == pytest.approx(3, rel=0.02)
    assert 10 ** column(found, "kurtosis")[0] == pytest.approx(3, abs=0.1)
    assert column(found, "skewness")[0] == pytest.approx(0, abs=0.05)
    assert 3.5 < 10 ** column(found, "crest")[0] < 5.5
    assert 10 ** column(found, "centroid")[0] == pytest.approx(5000, rel=0.02)  # the middle of 0 to 10 kHz
    assert 10 ** column(found, "energy_2500_5000")[0] == pytest.approx(0.25, rel=0.05)
    assert 10 ** column(found, "packet_3")[0] == pytest.approx(1 / 8, rel=0.1)
    assert column(found, "flatness")[0] == pytest.approx(0, abs=0.05)
    assert 10 ** column(found, "spectral_kurtosis")[0] < 3


def test_a_tone_is_in_its_band_and_in_its_packet() -> None:
    found = indicators(signal(tone(800), tone(7200)))
    share = 10**found.values
    names = found.names
    assert share[0, names.index("energy_600_1200")] > 0.99
    assert share[1, names.index("energy_5000_10000")] > 0.99
    assert share[0, names.index("packet_1")] > 0.75
    assert share[1, names.index("packet_5")] > 0.75
    np.testing.assert_allclose(10 ** column(found, "centroid"), [800, 7200], rtol=0.01)
    np.testing.assert_allclose(10 ** column(found, "crest"), np.sqrt(2), rtol=1e-3)
    np.testing.assert_allclose(10 ** column(found, "kurtosis"), 1.5, rtol=1e-3)
    assert column(found, "flatness").max() < -2


def test_a_packet_holds_the_same_frequencies_at_any_rate() -> None:
    """At 20 480 Hz, the rate of IMS, a tree over the record as it is would put 4 kHz in the fourth packet."""
    for rate in (20_480.0, 25_600.0, 51_200.0):
        found = indicators(signal(tone(4000, round(rate), rate), rate_hz=rate))
        packets = [column(found, f"packet_{node}")[0] for node in range(1, 9)]
        assert np.argmax(packets) == 2


def test_a_band_that_does_not_fit_in_the_rate_does_not_exist() -> None:
    found = indicators(signal(noise(), rate_hz=12_000.0))
    assert np.isnan(column(found, "energy_5000_10000")).all()
    assert np.isfinite(column(found, "energy_2500_5000")).all()


def test_shocks_raise_what_looks_for_them() -> None:
    since = np.mod(np.arange(32_768) / RATE, 1 / 20)
    shocks = 0.05 * noise() + np.exp(-1000 * since) * np.sin(2 * np.pi * 4000 * since)
    found = indicators(signal(shocks, noise()))
    for name in ("kurtosis", "crest", "spectral_kurtosis"):
        shocked, steady = column(found, name)
        assert shocked > steady + 0.3


class Sink:
    """Keeps what a dataset converts."""

    def __init__(self) -> None:
        self.trials: list[tuple[Matrix, Sequence[RecordRow]]] = []

    def trial(self, name: str, samples: Matrix, rows: Sequence[RecordRow], scale: float = 1.0) -> None:
        self.trials.append((samples, rows))


def test_the_lines_name_the_part_that_the_invented_bearings_have_damaged() -> None:
    """Those bearings come from another module, which makes their strikes in its own way."""
    source = Synthetic(Params(bearings=3, least_minutes=20, most_minutes=20, seconds=1.28))
    sink = Sink()
    source.convert(Path(), sink)
    for part, (samples, rows) in zip(("outer", "inner", "ball"), sink.trials, strict=True):
        x = Signal(np.ascontiguousarray(samples[-1].T), RATE, ("h", "v"), speed_hz=rows[-1].speed_hz)
        found = indicators(x, source.geometry(rows[-1].bearing))
        assert found.speed_hz == pytest.approx(35, rel=0.01)
        lines = np.stack([column(found, name) for name in ("outer", "inner", "ball")])
        assert (lines.argmax(axis=0) == ("outer", "inner", "ball").index(part)).all()


def test_without_the_speed_the_lines_do_not_exist() -> None:
    found = indicators(signal(noise(), speed_hz=None), XJTU)
    assert found.speed_hz is None
    missing = {name for name, value in zip(found.names, found.values[0], strict=True) if np.isnan(value)}
    assert missing == {"shaft", "outer", "inner", "ball"}
    without_geometry = indicators(signal(noise() + tone(35)))
    assert without_geometry.speed_hz == pytest.approx(35, abs=0.2)
    assert np.isnan(column(without_geometry, "outer")).all()
    assert np.isfinite(column(without_geometry, "shaft")).all()


def test_a_dead_channel_only_has_its_rms_and_does_not_touch_the_others() -> None:
    broken = noise(1)
    broken[5000] = np.inf
    found = indicators(signal(np.full(32_768, 2.0), noise(), broken), XJTU, entropy=True)
    assert column(found, "rms")[0] == 0
    assert np.isnan(found.values[0, 1:]).all()
    assert np.isnan(found.values[2]).all()
    np.testing.assert_array_equal(found.values[1], indicators(signal(noise()), XJTU, entropy=True).values[0])
    assert np.isnan(indicators(signal(np.zeros(32_768))).values[0, 1:]).all()


def test_a_short_record_only_has_its_rms() -> None:
    found = indicators(signal(noise(length=2559)), XJTU, entropy=True)
    assert np.isfinite(column(found, "rms")).all()
    assert np.isnan(found.values[:, 1:]).all()
    record_of_femto = indicators(signal(noise(length=2560)), XJTU, entropy=True)
    assert np.isfinite(column(record_of_femto, "entropy_5")).all()


@st.composite
def channels(draw: st.DrawFn) -> Single:
    """Noise, a tone, some peaks and an offset, in the steps of a good converter or of a bad one."""
    x = np.random.default_rng(draw(st.integers(0, 1000))).normal(draw(st.sampled_from([0.0, 9.8])), 1, 2560)
    x *= draw(st.sampled_from([0.0, 0.01, 1.0]))
    x += draw(st.sampled_from([0.0, 1.0])) * tone(draw(st.floats(1, 12_000)), 2560)
    for place, height in draw(st.lists(st.tuples(st.integers(0, 2559), st.floats(-20, 20)), max_size=4)):
        x[place] += height
    steps = draw(st.sampled_from([4, 1024]))
    return (np.round(x * steps) / steps).astype(np.float32)


records = st.tuples(channels(), channels(), channels()).map(np.stack)


@settings(max_examples=15, deadline=None)
@given(records, st.integers(-20, 20))
def test_the_amplitude_is_only_in_the_rms(samples: Single, power: int) -> None:
    """With a power of two every product is exact, and so is the comparison."""
    x = Signal(samples, RATE, ("a", "b", "c"), speed_hz=250.0)
    before, after = (
        indicators(x, XJTU, entropy=True),
        indicators(replace(x, samples=samples * 2.0**power), XJTU, entropy=True),
    )
    np.testing.assert_array_equal(after.values[:, 1:], before.values[:, 1:])
    np.testing.assert_array_equal(after.values[:, 0], before.values[:, 0] * 2.0**power)


@settings(max_examples=15, deadline=None)
@given(records, st.permutations(range(3)))
def test_another_order_of_the_channels_is_another_order_of_the_rows(samples: Single, order: list[int]) -> None:
    x = Signal(samples, RATE, ("a", "b", "c"), speed_hz=250.0)
    before = indicators(x, XJTU, entropy=True)
    after = indicators(replace(x, samples=samples[order]), XJTU, entropy=True)
    np.testing.assert_allclose(after.values, before.values[order], rtol=1e-6, atol=1e-6)
