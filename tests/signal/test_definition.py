"""The fingerprint of every parameter that changes a result, and the results themselves."""

from dataclasses import fields, is_dataclass, replace
from typing import Any

import numpy as np
import pytest

from neurophm.contracts.signals import Geometry, Signal
from neurophm.signal import definition
from neurophm.signal.definition import signal_version
from neurophm.signal.filters import band_pass, hampel
from neurophm.signal.indicators import indicators
from neurophm.signal.spectrum import order_spectrum
from neurophm.signal.transforms import Real
from neurophm.signal.wavelets import clean, scalogram
from neurophm.signal.windows import windows

PARAMETERS = [
    (name, field.name)
    for name, value in vars(definition).items()
    if is_dataclass(value) and not isinstance(value, type)
    for field in fields(value)
]


def another(value: float | str | tuple[float, ...]) -> float | str | tuple[float, ...]:
    if isinstance(value, tuple):
        return (*value, 1.0)
    return value + "2" if isinstance(value, str) else value + 1


def test_the_version_is_the_same_every_time() -> None:
    assert signal_version() == signal_version()
    assert len(signal_version()) == 64


@pytest.mark.parametrize(("name", "parameter"), PARAMETERS)
def test_every_parameter_changes_the_version(name: str, parameter: str, monkeypatch: pytest.MonkeyPatch) -> None:
    before = signal_version()
    value: Any = getattr(definition, name)
    monkeypatch.setattr(definition, name, replace(value, **{parameter: another(getattr(value, parameter))}))
    assert signal_version() != before


SAVED_VERSION = "09de54fdb9df0da5907d2b8ec03deb4851fe851f131d53bddd7fbe8bde332ea9"
SAVED = {
    "rms": 0.486349,
    "kurtosis": 0.4114,
    "crest": 0.595482,
    "skewness": 0.0293352,
    "energy_0_300": -0.216852,
    "energy_300_600": -2.06553,
    "energy_600_1200": -1.76776,
    "energy_1200_2500": -1.43203,
    "energy_2500_5000": -0.74388,
    "energy_5000_10000": -0.823746,
    "centroid": 3.28467,
    "flatness": -0.48342,
    "spectral_kurtosis": 0.457959,
    "packet_1": -0.243127,
    "packet_2": -1.26937,
    "packet_3": -0.8585,
    "packet_4": -1.31524,
    "packet_5": -1.33953,
    "packet_6": -1.31916,
    "packet_7": -1.32346,
    "packet_8": -1.32973,
    "shaft": 0.873609,
    "outer": 1.27471,
    "inner": 0.400244,
    "ball": 0.260779,
    "entropy_1": 1.13706,
    "entropy_2": 1.42651,
    "entropy_3": 1.32209,
    "entropy_4": 1.23062,
    "entropy_5": 1.12515,
    "order_spectrum": 1822.27,
    "scalogram": 4947.00,
    "band_pass": 3777.45,
    "clean": 8194.85,
    "hampel": 278.638,
    "windows": 20853.5,
}


def results() -> dict[str, float]:
    """Of a record that is the same in every version of NumPy: a shaft, strikes that ring and something like noise."""
    n = np.arange(25_600)
    since = np.mod(n / 25_600, 1 / (3.2 * 34.6))
    even = (n * n * 7919 % 10_007) / 10_007 - 0.5
    shaft = 0.5 * np.sin(2 * np.pi * 34.6 * n / 25_600)
    x = (shaft + np.exp(-1000 * since) * np.sin(2 * np.pi * 4000 * since) + even).astype(np.float32)
    signal = Signal(x[None], 25_600.0, ("c",), speed_hz=35.0)
    found = indicators(signal, Geometry(elements=8, diameter=7.92, pitch=34.55), entropy=True)
    return {
        **dict(zip(found.names, found.values[0].tolist(), strict=True)),
        "order_spectrum": size(order_spectrum(signal)),
        "scalogram": size(scalogram(x, 25_600.0)),
        "band_pass": size(band_pass(x, 25_600.0, (2500.0, 5500.0))),
        "clean": size(clean(x)),
        "hampel": size(hampel(x) - x),
        "windows": size(windows(signal)),
    }


def size(values: Real) -> float:
    return float(np.abs(values).sum(dtype=np.float64))


def test_another_result_needs_another_revision() -> None:
    """If it fails, the code gives other numbers than those that are already in tables and models.

    Raise the `revision` of what has changed, in `definition.py`, and write here the new version and the new numbers.
    """
    assert signal_version() == SAVED_VERSION
    assert results() == pytest.approx(SAVED, rel=1e-4, abs=1e-5)
