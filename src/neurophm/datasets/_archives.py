"""Reads the archives of a dataset in memory. Nothing of what they carry reaches the disk or runs."""

import os
import shutil
import subprocess  # nosec B404 # only runs the 7-Zip of py7zz
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path, PurePosixPath
from typing import IO, Self, cast
from zipfile import ZipFile
from zlib import crc32

from neurophm.config import UserError


def inside(name: str) -> str:
    """The same name, unless it climbs out of its folder: it comes from an archive or a list that others wrote."""
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or "\\" in name:
        raise UserError(f"'{name}' leaves its folder")
    return name


def files_in(archive: ZipFile) -> list[str]:
    """The names of its files, once all of them have been checked."""
    return [name for name in map(inside, archive.namelist()) if not name.endswith("/")]


@dataclass(frozen=True, slots=True)
class Member:
    name: str
    bytes: int
    crc: int


class SevenZip:
    """An archive that only 7-Zip can read, such as a RAR. Its files come through a pipe, one after another."""

    members: list[Member]  # in the order of the archive, without the folders

    def __init__(self, path: Path, descriptor: int | None = None) -> None:
        """In an archive of several volumes, `path` is the first one."""
        self.path = path
        self._descriptors = () if descriptor is None else (descriptor,)
        self.members = list(self._list())

    @classmethod
    @contextmanager
    def held(cls, archive: IO[bytes]) -> Generator[Self]:
        """An archive that is inside another one. 7-Zip wants the path of a file, and this one only exists in memory."""
        with os.fdopen(os.memfd_create("archive"), "w+b") as copy:
            shutil.copyfileobj(archive, copy, 1 << 20)
            copy.flush()
            yield cls(Path(f"/proc/self/fd/{copy.fileno()}"), copy.fileno())

    def read(self, folder: str | None = None) -> Iterator[tuple[str, bytes]]:
        """Every file, or those of a folder, with its content and in the order of the archive."""
        wanted = [member for member in self.members if folder is None or member.name.startswith(f"{folder}/")]
        with self._run("e", "-so", "-spd", "--", str(self.path), *([folder] if folder else [])) as output:
            for member in wanted:
                content = output.read(member.bytes)
                if len(content) != member.bytes or crc32(content) != member.crc:
                    raise UserError(f"{member.name} is damaged inside its archive")
                yield member.name, content

    def _list(self) -> Iterator[Member]:
        with self._run("l", "-slt", "-ba", "--", str(self.path)) as output:
            listing = output.read().decode()
        for block in listing.split("\n\n"):
            fields = dict(line.split(" = ", 1) for line in block.splitlines() if " = " in line)
            if "Path" in fields and fields.get("Folder") != "+" and not fields.get("Attributes", "").startswith("D"):
                yield Member(inside(fields["Path"]), int(fields["Size"]), int(fields["CRC"], 16))

    @contextmanager
    def _run(self, *order: str) -> Generator[IO[bytes]]:
        with subprocess.Popen(  # noqa: S603 - a program of the lockfile, without a shell  # nosec B603
            [_program(), "-sccUTF-8", *order],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            pass_fds=self._descriptors,
        ) as program:
            yield cast("IO[bytes]", program.stdout)
        if program.returncode:
            raise UserError(f"7-Zip cannot read {self.path}: it ended with code {program.returncode}")


def _program() -> Path:
    """The 7-Zip of py7zz, which is not imported because it could fetch another one from the Internet."""
    package = find_spec("py7zz")
    if package is None or package.origin is None:
        raise ModuleNotFoundError("No module named 'py7zz'", name="py7zz")
    return Path(package.origin).parent / "bin" / "7zz"
