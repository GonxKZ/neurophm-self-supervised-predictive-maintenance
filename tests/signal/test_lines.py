"""The speed and the lines of a fault, in records made from what the physics of a bearing says."""

from dataclasses import replace

import numpy as np
import pytest

from neurophm.contracts.arrays import Double
from neurophm.contracts.signals import Geometry
from neurophm.signal.definition import LINES
from neurophm.signal.lines import PARTS, Reading, read_lines

RATE = 25_600.0
NOMINAL = 35.0
XJTU = Geometry(elements=8, diameter=7.92, pitch=34.55)
IMS = Geometry(elements=16, diameter=0.331, pitch=2.815, contact_deg=15.17)
HUST = Geometry(elements=9, diameter=9, pitch=46)


def record(strikes_hz: float, changes_hz: float = 0.0, *, shaft_hz: float = 0.0, seconds: float = 1.28) -> Double:
    """Noise, the unbalance of the shaft and strikes that ring at 3.5 kHz.

    The rolling elements slip a little, so the strikes are not quite regular. `changes_hz` is how many times a second
    the damage goes in and out of the loaded zone.
    """
    rng = np.random.default_rng(round(strikes_hz * 1000))
    time = np.arange(round(seconds * RATE)) / RATE
    x = rng.normal(0, 0.3, len(time)) + 0.2 * np.sin(2 * np.pi * shaft_hz * time)
    for moment in np.cumsum(rng.normal(1, 0.005, int(seconds * strikes_hz))) / strikes_hz:
        since = time[time >= moment] - moment
        strength = 1 + 0.8 * np.cos(2 * np.pi * changes_hz * moment)
        x[len(time) - len(since) :] += strength * np.exp(-1000 * since) * np.sin(2 * np.pi * 3500 * since)
    return x


def read(x: Double, geometry: Geometry | None = XJTU) -> Reading:
    reading = read_lines(np.atleast_2d(x), RATE, NOMINAL, geometry)
    assert reading is not None
    return reading


@pytest.mark.parametrize("part", PARTS)
@pytest.mark.parametrize("geometry", [XJTU, IMS, HUST], ids=["xjtu", "ims", "hust"])
def test_the_line_of_the_damaged_part_stands_out(geometry: Geometry, part: str) -> None:
    """With the shaft 1.8 % slower than nominal and a contact angle that the load has opened by 20 degrees."""
    speed = 0.982 * NOMINAL
    real = replace(geometry, contact_deg=geometry.contact_deg + 20).orders()
    order = getattr(real, part)
    turns = {"outer": 0.0, "inner": 1.0, "ball": real.cage}[part]
    reading = read(record(order * speed, turns * speed, shaft_hz=speed), geometry)
    assert reading.speed_hz == pytest.approx(speed, abs=0.25 / 1.28)  # a quarter of what the record can tell apart
    assert PARTS[reading.faults[0].argmax()] == part
    assert reading.faults[0].max() > 0.8
    assert reading.orders[0, PARTS.index(part)] == pytest.approx(order, abs=1 / (1.28 * speed))


def test_noise_has_neither_lines_nor_speed() -> None:
    for seed in range(20):
        reading = read(np.random.default_rng(seed).normal(0, 1, (2, 32_768)))
        assert reading.speed_hz is None
        assert reading.shaft.max() < 0.5
        assert reading.faults.max() < 0.5


def test_without_a_peak_of_the_shaft_the_orders_are_those_of_the_nominal_speed() -> None:
    reading = read(record(3.1 * 0.99 * NOMINAL))
    assert reading.speed_hz is None
    assert PARTS[reading.faults[0].argmax()] == "outer"
    assert reading.orders[0, 0] == pytest.approx(3.1 * 0.99, abs=0.02)


def test_without_geometry_there_is_only_the_speed() -> None:
    reading = read(record(3.1 * NOMINAL, shaft_hz=NOMINAL), None)
    assert reading.speed_hz == pytest.approx(NOMINAL, abs=0.2)
    assert np.isnan(reading.faults).all()
    assert np.isnan(reading.orders).all()


def test_each_channel_has_its_own_lines() -> None:
    damaged = record(3.1 * NOMINAL, shaft_hz=NOMINAL)
    healthy = record(1e-9, shaft_hz=NOMINAL)
    reading = read(np.stack([damaged, healthy]))
    assert reading.faults[0, 0] > 0.8
    assert reading.faults[1].max() < 0.5
    assert (reading.shaft > 0.5).all()  # the shaft is the same for the two


def test_a_multiple_of_the_shaft_is_not_a_fault() -> None:
    """The fifth one is at 1.7 % from the inner race of this bearing, and a coupling or a bent shaft raises it."""
    time = np.arange(32_768) / RATE
    noise = np.random.default_rng(0).normal(0, 1, len(time))
    x = np.atleast_2d((1 + 0.4 * np.cos(2 * np.pi * 5 * NOMINAL * time)) * noise + np.sin(2 * np.pi * NOMINAL * time))
    reading = read(x)
    assert abs(reading.orders[0, 1] - 5) > LINES.lobe / (1.28 * NOMINAL)
    assert reading.faults[0].max() < 0.5
    careless = read_lines(x, RATE, NOMINAL, XJTU, replace(LINES, apart=0.0, lobe=0.0))
    assert careless is not None
    assert careless.orders[0, 1] == pytest.approx(5, abs=0.02)
    assert careless.faults[0, 1] > reading.faults[0, 1]


def test_a_record_of_a_few_turns_cannot_tell_the_lines_apart() -> None:
    """Those of FEMTO last 0.1 s, three turns: peaks 0.7 turns wide would be everywhere."""
    assert read_lines(np.ones((1, 2560)), RATE, 30.0, XJTU) is None
