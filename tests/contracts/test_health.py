"""Which health rule applies to a bearing."""

from pathlib import Path

import pytest

from neurophm.config import UserError, read_toml
from neurophm.contracts.health import HealthRules


def test_the_most_specific_rule_wins(tmp_path: Path) -> None:
    path = tmp_path / "health.toml"
    path.write_text(
        "version = 1\n[exceptions.ims]\nhealthy_minutes = 1440\n"
        "[exceptions.'a/1']\nhealthy_minutes = 5\n[exceptions.a]\nhealthy_minutes = 7\n"
    )
    rules = read_toml(path, HealthRules)
    assert [rules.of(b).healthy_minutes for b in ("ims/1-3", "a/1", "a/2", "b/1")] == [1440, 5, 7, 15]


def test_a_rule_does_not_smooth_over_more_records_than_fit_in_memory(tmp_path: Path) -> None:
    path = tmp_path / "health.toml"
    path.write_text("version = 1\ndefault.smoothing = 1_000_000_000_000\n")
    with pytest.raises(UserError, match=r"default\.smoothing: Input should be less than or equal to 1000"):
        read_toml(path, HealthRules)
