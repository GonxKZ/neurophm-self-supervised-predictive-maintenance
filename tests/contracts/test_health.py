"""Which health rule applies to a bearing."""

from pathlib import Path

from neurophm.config import read_toml
from neurophm.contracts.health import HealthRules


def test_the_most_specific_rule_wins(tmp_path: Path) -> None:
    path = tmp_path / "health.toml"
    path.write_text(
        "version = 1\n[exceptions.ims]\nhealthy_minutes = 1440\n"
        "[exceptions.'a/1']\nhealthy_minutes = 5\n[exceptions.a]\nhealthy_minutes = 7\n"
    )
    rules = read_toml(path, HealthRules)
    assert [rules.of(b).healthy_minutes for b in ("ims/1-3", "a/1", "a/2", "b/1")] == [1440, 5, 7, 15]
