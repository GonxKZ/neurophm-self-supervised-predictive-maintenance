"""The tables of `docs/senal.md` say what the results that are kept say, and nothing that means nothing."""

import json
import runpy
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).parents[2]
type Tables = Callable[[dict[str, Any]], list[str]]


@pytest.fixture(scope="module")
def tables() -> Tables:
    return runpy.run_path(str(ROOT / "benchmarks" / "chain.py"))["tables"]


def result(name: str) -> dict[str, Any]:
    return json.loads((ROOT / "results" / "profile" / f"{name}.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", ["chain", "lines"])
def test_the_document_has_the_tables_of_the_results(name: str, tables: Tables) -> None:
    """If it fails, copy there what `python benchmarks/chain.py tables results/profile/<name>.json` prints."""
    document = (ROOT / "docs" / "senal.md").read_text(encoding="utf-8")
    kept = result(name)
    assert not kept["changed"], "the code that gave these results is in no commit"
    for table in tables(kept):
        assert table in document


def test_the_time_of_a_processor_that_was_held_back_is_not_published(tables: Tables) -> None:
    kept = result("chain")
    (free,), (held_back,) = (tables({**kept, "held_back": value}) for value in (False, True))
    assert " ms" in free
    assert " ms" not in held_back
    assert " %" in held_back
