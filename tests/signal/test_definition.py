"""The fingerprint of every parameter that changes a result."""

from dataclasses import fields, is_dataclass, replace
from typing import Any

import pytest

from neurophm.signal import definition
from neurophm.signal.definition import signal_version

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
