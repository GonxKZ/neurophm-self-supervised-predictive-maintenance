"""`neurophm report`: the tables of the pages come from results/, and nobody writes a figure by hand."""

from pathlib import Path

import pytest

from evaluation.published import ROOT, repository
from neurophm.cli import main


def test_the_pages_of_this_repository_are_up_to_date(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """If it fails, `neurophm report` writes them again."""
    monkeypatch.chdir(ROOT)
    code = main(["report", "--check"])
    assert (capsys.readouterr().out, code) == ("every table is up to date\n", 0)


def test_it_writes_the_pages_and_the_check_only_looks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(repository(tmp_path))
    page = tmp_path / "docs" / "resultados" / "hipotesis.md"
    page.parent.mkdir()
    page.write_text("# Hipótesis\n\n<!-- table: hypotheses -->\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("# Nada que enseñar\n", encoding="utf-8")

    assert main(["report", "--check"]) == 1
    message = "docs/resultados/hipotesis.md: its tables are not the ones that results/ gives; run `neurophm report`\n"
    assert capsys.readouterr().out == message
    assert "| H1 |" not in page.read_text(encoding="utf-8")

    assert main(["report"]) == 0
    assert capsys.readouterr().out == "docs/resultados/hipotesis.md: written\n"
    assert page.read_text(encoding="utf-8").count("sin datos todavía") == 10
    assert main(["report", "--check"]) == 0

    page.write_text(page.read_text(encoding="utf-8").replace("sin datos todavía", "se cumple", 1), encoding="utf-8")
    assert main(["report", "--check"]) == 1


def test_a_mark_without_its_table_is_explained(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(repository(tmp_path))
    (tmp_path / "README.md").write_text("<!-- table: baselines/life -->\n")
    assert main(["report"]) == 1
    message = "README.md: no results/<topic>/tables.toml declares baselines/life; there are hypotheses"
    assert capsys.readouterr().err == f"neurophm: {message}\n"
