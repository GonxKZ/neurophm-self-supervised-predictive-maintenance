"""The files that were written before measuring any network, and the changes that came after.

protocol/frozen.toml has the SHA-256 that they had that day, and nobody changes it. Whoever touches one of them adds
a file to protocol/deviations/ with the new SHA-256, the reason and the results that have to be measured again. That
way a threshold cannot move after seeing the answer without leaving a trace.
"""

import tomllib
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

from pydantic import Field

from neurophm.config import Strict, UserError, check, explaining, read_toml
from neurophm.contracts.runs import RunRecord, Sha256
from neurophm.files import sha256_of

type Day = Annotated[str, Field(pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")]


class Frozen(Strict):
    """protocol/frozen.toml: the path of each file from the root of the repository, and its SHA-256."""

    date: Day
    files: dict[str, Sha256]


class Deviation(Strict):
    """What a file of protocol/deviations/ says between its two lines with +++. The reason goes below, in words."""

    date: Day
    file: str
    replaces: Sha256
    sha256: Sha256
    affects: tuple[str, ...]  # the folders of results/ whose runs no longer count


class Protocol:
    def __init__(self, root: Path) -> None:
        self._root = root
        folder = root / "protocol"
        frozen = read_toml(folder / "frozen.toml", Frozen)
        changes = [_read(path) for path in sorted((folder / "deviations").glob("*.md")) if path.name != "README.md"]
        self._first = frozen.files
        self._changes = {file: _in_order(file, first, changes) for file, first in frozen.files.items()}
        for change in changes:
            if change.file not in frozen.files:
                raise UserError(f"protocol/deviations: {change.file} is not a frozen file")

    def check(self) -> None:
        """Nothing frozen has changed without saying why."""
        for file, changes in self._changes.items():
            last, now = changes[-1].sha256 if changes else self._first[file], sha256_of(self._root / file)
            if now != last:
                raise UserError(
                    f"{file} is frozen, and it has changed. Go back, or add a file to protocol/deviations/ with the "
                    f'reason below this header:\n+++\ndate = "{datetime.now(UTC):%Y-%m-%d}"\nfile = "{file}"\n'
                    f'replaces = "{last}"\nsha256 = "{now}"\naffects = []\n+++'
                )

    def check_run(self, record: RunRecord, topic: str) -> None:
        """A table is made of finished runs, of a commit that anybody can go back to, measured with the same rules."""
        if record.status != "done":
            raise UserError(f"the run {record.id} is {record.status}: only a finished one can back a table")
        if record.code.dirty:
            raise UserError(f"the run {record.id} had changes that are not in Git: nobody could repeat it")
        used = {
            "protocol/splits.toml": record.data.splits_sha256,
            "protocol/health.toml": record.data.health_sha256,
            "protocol/PROTOCOL.md": record.data.protocol_sha256,
        }
        for file, sha256 in used.items():
            if sha256 not in self._valid(file, topic):
                raise UserError(f"the run {record.id} used another version of {file}: launch it again for {topic}")

    def _valid(self, file: str, topic: str) -> set[str]:
        """The versions of a file that still count for a folder of results/: from the last change that affects it."""
        versions = [self._first[file]]
        for change in self._changes[file]:
            versions = [change.sha256] if topic in change.affects else [*versions, change.sha256]
        return set(versions)


def _read(path: Path) -> Deviation:
    with explaining(path):
        before, *rest = path.read_text(encoding="utf-8").split("+++\n", maxsplit=2)
        if before or len(rest) != 2 or not rest[1].strip():
            raise UserError("it has to be a header between two lines with +++ and, below it, the reason")
        return check(Deviation, tomllib.loads(rest[0]))


def _in_order(file: str, first: str, changes: list[Deviation]) -> list[Deviation]:
    """The changes of one file, each one after the one that it replaces."""
    left, chain, last = [change for change in changes if change.file == file], list[Deviation](), first
    while left:
        following = [change for change in left if change.replaces == last]
        if len(following) != 1:
            raise UserError(
                f"protocol/deviations: {len(following)} files say that they replace the version {last} of {file}"
            )
        chain += following
        left.remove(following[0])
        last = following[0].sha256
    return chain
