"""How a table is declared, where the pages show it and what makes it impossible."""

from pathlib import Path

import pytest

from evaluation.published import ROOT, publish, repository
from neurophm.config import UserError
from neurophm.contracts.runs import Measure
from neurophm.evaluation.tables import fill, stale_pages

SPLIT = "femto-life/official"
FEMTO = tuple(f"femto/{name}" for name in ("1_3", "1_4", "1_5", "1_6", "1_7", "2_3", "2_4", "2_5", "2_6", "2_7", "3_3"))
# Each group is scored by itself, after learning from the other nine and choosing with the three that are left
XJTU = [(f"xjtu-life/group-{at}", f"xjtu-sy/{condition}_{at}", 9) for at in range(1, 6) for condition in "123"]
RUN = "20270101-000000-invented"
TABLE = f"""
[life]
runs = ["{RUN}"]
corner = "Método"
one_seed = ["constant"]
metric = "mae_256"
splits = ["femto-life"]
rows = [
  {{ text = "Constante", method = "constant", simple = true }},
  {{ text = "Red", method = "network" }},
]
columns = [
  {{ text = "Error (min)" }},
  {{ text = "Menos que la constante", against = {{ method = "constant" }} }},
]
"""


def errors(method: str, error: float, seeds: int = 1) -> list[Measure]:
    return [
        Measure(method, seed, SPLIT, bearing, metric, value)
        for seed in range(seeds)
        for at, bearing in enumerate(FEMTO)
        for metric, value in (("instants_256", 100 + at), ("mae_256", error))
    ]


MEASURES = [*errors("constant", 40), *errors("network", 19.75, seeds=3)]


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """One published run, its table and a page that shows it."""
    repository(tmp_path)
    publish(tmp_path, f"baselines/{RUN}", MEASURES, seeds=(0, 1, 2))
    (tmp_path / "results" / "baselines" / "tables.toml").write_text(TABLE)
    (tmp_path / "docs" / "page.md").write_text("# Page\n\n<!-- table: baselines/life -->\n\nAnd more text.\n")
    return tmp_path


def page(root: Path) -> str:
    """The page once it is up to date."""
    for path, text in stale_pages(root).items():
        path.write_text(text)
    assert stale_pages(root) == {}
    return (root / "docs" / "page.md").read_text()


def test_a_page_shows_the_table_of_its_mark(root: Path) -> None:
    assert (
        page(root)
        == f"""# Page

<!-- table: baselines/life -->

| Método | Error (min) | Menos que la constante |
| --- | ---: | ---: |
| *Constante* | 40,0 [40,0; 40,0] | 0 % [0 %; 0 %] |
| Red | 19,8 [19,8; 19,8] | 50 % [50 %; 50 %] |

Entre corchetes, el intervalo del 95 %. En cursiva, los métodos sencillos. Sale de `{RUN}` \
(`neurophm experiment configs/invented.toml`, commit `aaaaaaa`).

<!-- /table -->

And more text.
"""
    )


def test_a_page_with_an_old_figure_is_stale(root: Path) -> None:
    text = page(root)
    (root / "docs" / "page.md").write_text(text.replace("19,8 [", "9,8 ["))
    assert stale_pages(root) == {root / "docs" / "page.md": text}


def test_the_marks_do_not_touch_the_rest_of_the_page() -> None:
    def table(name: str) -> str:
        return f"| {name} |"

    whole = "a\n<!-- table: x/one -->\n\n| x/one |\n\n<!-- /table -->\nb"
    assert fill("a\n<!-- table: x/one -->\nb", table) == whole
    assert fill(whole, table) == whole
    assert fill(whole.replace("| x/one |", "| old |\n| older |"), table) == whole
    two = "<!-- table: x/one -->\n<!-- table: x/two -->\n\n| old |\n\n<!-- /table -->"
    assert fill(two, table).split("\n") == [
        *("<!-- table: x/one -->", "", "| x/one |", "", "<!-- /table -->"),
        *("<!-- table: x/two -->", "", "| x/two |", "", "<!-- /table -->"),
    ]
    example = "```markdown\n<!-- table: topic/name -->\n```"
    assert fill(example, table) == example


def test_a_seed_that_is_missing_is_in_the_table(root: Path) -> None:
    rows = [row for row in MEASURES if (row.method, row.seed) != ("network", 1)]
    publish(root, "baselines/20270102-000000-short", rows, seeds=(0, 1, 2))
    declare(root, TABLE.replace(RUN, "20270102-000000-short"))
    missing = f"falta la semilla 1 de network en {SPLIT}"
    assert f"| Red | {missing} | {missing} |" in page(root)
    assert "| *Constante* | 40,0 [" in page(root)


def declare(root: Path, text: str) -> None:
    (root / "results" / "baselines" / "tables.toml").write_text(text)


def refused(root: Path, message: str) -> None:
    with pytest.raises(UserError, match=message):
        stale_pages(root)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"status": "interrupted"}, "is interrupted: only a finished one can back a table"),
        ({"code": {"commit": "a" * 40, "dirty": True, "lock_sha256": None, "source_sha256": "0" * 64}}, "not in Git"),
        ({"data": {"signal_version": "0" * 64}}, r"used another version of protocol/splits\.toml"),
    ],
)
def test_a_run_that_nobody_could_repeat_is_refused(root: Path, changes: dict[str, object], message: str) -> None:
    publish(root, "baselines/20270102-000000-other", MEASURES, changes=changes)
    declare(root, TABLE.replace(RUN, "20270102-000000-other"))
    refused(root, f"page.md: table baselines/life: the run 20270102-000000-other .*{message}")


def test_a_method_that_was_scored_at_other_instants_is_refused(root: Path) -> None:
    moved = [row._replace(value=row.value + 1) if row.metric == "instants_256" else row for row in errors("line", 30)]
    publish(root, "baselines/20270102-000000-line", moved)
    row = '  { text = "Recta", method = "line" },\n  { text = "Red"'
    declare(root, TABLE.replace(f'"{RUN}"', f'"{RUN}", "20270102-000000-line"').replace('  { text = "Red"', row))
    refused(root, "constant and line are scored in other instants in femto/1_3, .*: 100 and 101")


@pytest.mark.parametrize(
    ("right", "wrong", "message"),
    [
        (", simple = true", "", "no line has `simple = true`"),
        ('"Red", method', '"Red", labels = 2, method', "network has no mae_256 .* 2 labels"),
        ('method = "network"', 'method = "net"', "'Red', .*: its runs did not measure net; "),
        ('metric = "mae_256"\n', "", "'Constante', 'Error .*: it needs a method, a metric"),
        ('"Error (min)"', '"Error", method = "network"', "the row and the column both say method"),
        ("corner", "corners", "life.corners: Extra inputs are not permitted"),
        ("against = {", 'show = "seeds", against = {', "a comparison is always shown with its interval"),
        (RUN, "20270101-000000-lost", r"20270101-000000-lost/run\.json does not exist"),
        ("[life]", "[death]", "declares baselines/life; there are hypotheses, baselines/death"),
    ],
)
def test_a_mistake_in_the_declaration_is_explained(root: Path, right: str, wrong: str, message: str) -> None:
    assert right in TABLE
    declare(root, TABLE.replace(right, wrong))
    refused(root, message)


def test_a_page_that_cannot_be_read_is_named(root: Path) -> None:
    (root / "docs" / "other.md").write_bytes(b"\xff")
    refused(root, r"other\.md: 'utf-8' codec can't decode")


def test_two_runs_that_disagree_are_refused(root: Path) -> None:
    publish(root, "baselines/20270102-000000-again", errors("constant", 40))
    declare(root, TABLE.replace(f'"{RUN}"', f'"{RUN}", "20270102-000000-again"'))
    assert "| *Constante* | 40,0 [40,0; 40,0] |" in page(root)
    publish(root, "baselines/20270103-000000-other", errors("constant", 41))
    declare(root, TABLE.replace(f'"{RUN}"', f'"{RUN}", "20270103-000000-other"'))
    refused(root, f"{RUN} and 20270103-000000-other disagree about the mae_256 of constant in femto/1_3")


def test_the_ten_hypotheses_have_their_row_with_and_without_data(root: Path) -> None:
    (root / "docs" / "page.md").write_text("<!-- table: hypotheses -->")
    empty = page(root)
    assert empty.count("| — | — | sin datos todavía |") == 10
    assert "Entre corchetes" not in empty
    rows = [
        Measure(method, seed, split, bearing, metric, value, labels)
        for method, error, seeds in (("chosen_network", 36.0, 3), ("rms_line", 30.0, 1))
        for seed in range(seeds)
        for split, bearing, labels in (*XJTU, *((SPLIT, bearing, 6) for bearing in FEMTO))
        for metric, value in (("instants_256", 50.0), ("mae_256", error))
    ]
    publish(root, "labels/20270201-000000-labels", rows, seeds=(0, 1, 2))
    lines = page(root).splitlines()
    found = next(line for line in lines if line.startswith("| H4 |"))
    assert "error que quita: \N{MINUS SIGN}20 % [\N{MINUS SIGN}20 %; \N{MINUS SIGN}20 %] | 1,000 | se refuta |" in found
    assert sum("sin datos todavía" in line for line in lines) == 9
    assert "La *p* está corregida multiplicando por diez, porque faltan hipótesis por medir." in "\n".join(lines)


def test_the_example_of_the_guide_works_as_it_is(root: Path) -> None:
    guide = (ROOT / "docs" / "evaluacion.md").read_text(encoding="utf-8")
    declare(root, guide.split("```toml\n")[1].split("```")[0])
    rows = [
        Measure(method, seed, split, bearing, metric, value, labels)
        for method, error, seeds in (("constant", 40.0, 1), ("rms_line", 39.5, 1), ("scratch", 29.5, 3))
        for seed in range(seeds)
        for split, bearing, labels in XJTU
        for metric, value in (("instants_256", 50.0), ("mae_256", error))
    ]
    publish(root, "baselines/20270110-101500-life-baselines", rows, seeds=(0, 1, 2))
    assert "| Red | 29,5 [29,5; 29,5] | 25 % [25 %; 25 %] | 0 de 15 |" in page(root)
