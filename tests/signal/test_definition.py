"""The fingerprint of every parameter that changes a result."""

from dataclasses import asdict, fields, replace

import pytest
from neurophm.signal.definition import WINDOWS, Windows, signal_version

from neurophm.signal import definition


def test_the_version_is_the_same_every_time() -> None:
    assert signal_version() == signal_version()
    assert len(signal_version()) == 64


@pytest.mark.parametrize("name", [field.name for field in fields(Windows)])
def test_every_parameter_changes_the_version(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    before = signal_version()
    monkeypatch.setattr(definition, "WINDOWS", replace(WINDOWS, **{name: asdict(WINDOWS)[name] + 1}))
    assert signal_version() != before
