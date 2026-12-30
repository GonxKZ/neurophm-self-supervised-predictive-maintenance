"""The tables of the pages, made again every time from what `neurophm runs publish` copied to results/.

results/<topic>/tables.toml declares them, and a page shows one where it has its name alone in a line:
`<!-- table: <topic>/<name> -->`. docs/evaluacion.md explains how to add another.
"""

import re
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, RootModel, model_validator

from neurophm.config import Strict, UserError, explaining, read_toml
from neurophm.contracts.runs import RunRecord
from neurophm.contracts.splits import Splits
from neurophm.evaluation.cells import Cell, Reader, number, percentage
from neurophm.evaluation.hypotheses import Outcome, Quantity, Verdict, decide
from neurophm.evaluation.protocol import Protocol
from neurophm.evaluation.results import Labels, Query, Results
from neurophm.runs import read_measures, read_run

_MARK, _END = re.compile(r"<!-- table: (\S+) -->"), "<!-- /table -->"
_HYPOTHESES = "hypotheses"  # the one that nobody declares


class Against(Strict):
    """The other side of a comparison: the same cell, with what is said here instead."""

    method: str | None = None
    setting: str | None = None


class Part(Strict):
    """What a cell shows. Its row and its column say one part each, and the table what is common to all of them."""

    method: str | None = None
    metric: str | None = None
    splits: tuple[str, ...] | None = None  # "xjtu-life" stands for all of its folds
    labels: Labels | None = None  # none, if it is not said
    setting: str | None = None
    bearing: str | None = None  # only this one, instead of the mean of all of them
    against: Against | None = None
    show: Literal["interval", "value", "seeds"] | None = None
    digits: Annotated[int, Field(ge=0, le=6)] | None = None

    @model_validator(mode="after")
    def _shows_one_thing(self) -> Self:
        if self.against and self.show:
            raise ValueError("a comparison is always shown with its interval")
        return self


class Line(Part):
    text: str
    simple: bool = False  # one of the methods that have to be there, even if they win


class Table(Part):
    runs: Annotated[tuple[str, ...], Field(min_length=1)]
    corner: str = ""  # what the rows are
    one_seed: tuple[str, ...] = ()  # the methods without randomness; the others need all the seeds of their runs
    rows: Annotated[tuple[Line, ...], Field(min_length=1)]
    columns: Annotated[tuple[Line, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def _has_a_simple_method(self) -> Self:
        if not any(line.simple for line in (*self.rows, *self.columns)):
            raise ValueError("no line has `simple = true`, and every table shows its simple methods, even if they win")
        return self


class TableFile(RootModel[dict[str, Table]]):
    """results/<topic>/tables.toml, with one section for each table."""


def stale_pages(root: Path) -> dict[Path, str]:
    """The pages whose tables are not the ones that results/ gives, with the text that they should have."""
    book, stale = _Book(root), dict[Path, str]()
    for page in (*root.glob("README.md"), *sorted((root / "docs").rglob("*.md"))):
        with explaining(page):
            before = page.read_text(encoding="utf-8")
            after = fill(before, book.table)
        if after != before:
            stale[page] = after
    return stale


def fill(page: str, table: Callable[[str], str]) -> str:
    """A page with each table below its mark. The one that closes it is added the first time."""
    lines, done, at, code = page.split("\n"), list[str](), 0, False
    while at < len(lines):
        line = lines[at]
        done.append(line)
        at += 1
        code ^= line.startswith("```")  # an example of how to write a mark is not a mark
        mark = None if code else _MARK.fullmatch(line)
        if mark is None:
            continue
        rest = lines[at:]
        following = next((place for place, other in enumerate(rest) if _MARK.fullmatch(other)), len(rest))
        if _END in rest[:following]:
            at += rest.index(_END) + 1
        done += ["", table(mark[1]), "", _END]
    return "\n".join(done)


class _Book:
    """All the tables of a repository, by the name that the pages give them."""

    def __init__(self, root: Path) -> None:
        self._results = root / "results"
        self._protocol = Protocol(root)
        self._protocol.check()
        self._splits = read_toml(root / "protocol" / "splits.toml", Splits)
        self._tables = {
            f"{path.parent.name}/{name}": table
            for path in sorted(self._results.glob("*/tables.toml"))
            for name, table in read_toml(path, TableFile).root.items()
        }
        self._made: dict[str, str] = {}

    def table(self, name: str) -> str:
        if name not in self._made:
            if name != _HYPOTHESES and name not in self._tables:
                known = ", ".join([_HYPOTHESES, *self._tables])
                raise UserError(f"no results/<topic>/tables.toml declares {name}; there are {known}")
            with explaining(f"table {name}"):
                self._made[name] = self._hypotheses() if name == _HYPOTHESES else self._declared(name)
        return self._made[name]

    def _record(self, run: Path) -> RunRecord:
        """Only of a run that can back a table."""
        record = read_run(run)
        self._protocol.check_run(record, topic=run.parent.name)
        return record

    def _declared(self, name: str) -> str:
        table = self._tables[name]
        runs = [self._results / Path(name).parent / run for run in table.runs]
        records = [self._record(run) for run in runs]
        seeds = defaultdict[str, set[int]](set)
        for run, record in zip(runs, records, strict=True):
            for method in {measure.method for measure in read_measures(run)}:
                seeds[method].update((0,) if method in table.one_seed else record.seeds)
        reader = Reader(Results(read_measures(*runs), self._splits))
        body = [
            [_title(row), *(reader.text(_cell(table, row, column, seeds)) for column in table.columns)]
            for row in table.rows
        ]
        lines = _markdown([table.corner, *map(_title, table.columns)], body, " ---: |")
        brackets = "Entre corchetes, el intervalo del 95 %. " if any("[" in line for line in lines[2:]) else ""
        source = "; ".join(map(_source, records))
        return "\n".join([*lines, "", f"{brackets}En cursiva, los métodos sencillos. Sale de {source}."])

    def _hypotheses(self) -> str:
        runs = [path.parent for path in sorted(self._results.glob("*/*/run.json"))]
        for run in runs:
            self._record(run)
        verdicts = decide(read_measures(*runs), self._splits)
        head = ["", "Qué afirma", "Se esperaba", "Medido", "*p*", "Resultado"]
        lines = _markdown(head, [_verdict(verdict) for verdict in verdicts], " --- |")
        known = sum(verdict.p is not None for verdict in verdicts)
        if known:
            how = "con Holm" if known == len(verdicts) else "multiplicando por diez, porque faltan hipótesis por medir"
            lines += ["", f"Entre corchetes, el intervalo del 95 %. La *p* está corregida {how}."]
        return "\n".join(lines)


def _cell(table: Table, row: Line, column: Line, seeds: dict[str, set[int]]) -> Cell:
    """The three parts together. Two lines that say the same thing would hide one of them."""
    where = f"'{row.text}', '{column.text}'"
    common, *own = (
        part.model_dump(include=set(Part.model_fields), exclude_unset=True) for part in (table, row, column)
    )
    if twice := own[0].keys() & own[1].keys():
        raise UserError(f"{where}: the row and the column both say {', '.join(sorted(twice))}")
    said = Part.model_validate({**common, **own[0], **own[1]})
    if said.method is None or said.metric is None or said.splits is None:
        raise UserError(f"{where}: it needs a method, a metric and its splits")

    def query(method: str, metric: str, splits: tuple[str, ...], setting: str | None) -> Query:
        if method not in seeds:
            raise UserError(f"{where}: its runs did not measure {method}; there are {', '.join(sorted(seeds))}")
        return Query(method, metric, splits, said.labels or 0, setting or "", tuple(sorted(seeds[method])))

    asked = query(said.method, said.metric, said.splits, said.setting)
    against = None
    if other := said.against:
        setting = said.setting if other.setting is None else other.setting
        against = query(other.method or said.method, said.metric, said.splits, setting)
    return Cell(asked, against, said.bearing, said.show or "interval", said.digits)


def _title(line: Line) -> str:
    return f"*{line.text}*" if line.simple else line.text


def _markdown(head: Sequence[str], body: Sequence[Sequence[str]], rule: str) -> list[str]:
    lines = [f"| {' | '.join(row)} |" for row in (head, *body)]
    return [lines[0], "| --- |" + rule * (len(head) - 1), *lines[1:]]


def _source(record: RunRecord) -> str:
    """Which order repeats it, and in which version of the code."""
    return f"`{record.id}` (`{' '.join(record.command)}`, commit `{(record.code.commit or '')[:7]}`)"


_OUTCOMES: dict[Outcome, str] = {
    "holds": "se cumple",
    "refuted": "se refuta",
    "inconclusive": "no es concluyente",
    "incomplete": "sin terminar",
    "no data": "sin datos todavía",
}


def _verdict(verdict: Verdict) -> list[str]:
    measured = "<br>".join(map(_measured, verdict.quantities)) or verdict.missing or "—"
    p = "—" if verdict.p is None else "< 0,001" if verdict.p < 0.001 else number(verdict.p, 3)
    return [verdict.name, verdict.statement, verdict.expected, measured, p, _OUTCOMES[verdict.outcome]]


def _measured(quantity: Quantity) -> str:
    def write(value: float) -> str:
        if quantity.unit == "share":
            return percentage(value)
        return number(value, 2, "+") if quantity.unit == "points" else f"{number(value, 1, '+')} min"

    return f"{quantity.what}: {write(quantity.value)} [{write(quantity.low)}; {write(quantity.high)}]"
