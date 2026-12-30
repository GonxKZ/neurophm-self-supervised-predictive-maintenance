"""Archives that others made, read without writing on the disk what they carry."""

import io
from pathlib import Path
from zipfile import ZipFile

import pytest

from datasets.originals import packed
from neurophm.config import UserError
from neurophm.datasets import _archives
from neurophm.datasets._archives import SevenZip, files_in

FILES = {"bearing/10.csv": b"ten", "bearing/2.csv": b"two", "bearing/10b/1.csv": b"another", "bearing2/1.csv": b"one"}


@pytest.fixture
def archive(tmp_path: Path) -> Path:
    """7-Zip looks at the content and not at the name. Nobody can make a RAR without the program of its owner."""
    path = tmp_path / "trial.rar"
    path.write_bytes(packed({"bearing/": b"", **FILES}))
    return path


def test_the_files_come_with_their_names_and_in_the_order_of_the_archive(archive: Path) -> None:
    """And without the folders, which some archives also list."""
    with ZipFile(archive) as same:
        assert files_in(same) == list(FILES)
    whole = SevenZip(archive)
    assert [(member.name, member.bytes) for member in whole.members] == [(k, len(v)) for k, v in FILES.items()]
    assert list(whole.read()) == list(FILES.items())


def test_a_folder_is_not_confused_with_another_whose_name_begins_the_same(archive: Path) -> None:
    whole = SevenZip(archive)
    assert [name for name, _ in whole.read("bearing")] == ["bearing/10.csv", "bearing/2.csv", "bearing/10b/1.csv"]
    assert list(whole.read("bearing2")) == [("bearing2/1.csv", b"one")]


def test_an_archive_inside_another_is_read_from_memory(tmp_path: Path) -> None:
    before = set(tmp_path.iterdir())
    with SevenZip.held(io.BytesIO(packed(FILES))) as whole:
        assert list(whole.read()) == list(FILES.items())
    assert set(tmp_path.iterdir()) == before


def test_whoever_stops_reading_half_way_leaves_nothing_running(archive: Path) -> None:
    for name, _ in SevenZip(archive).read():
        assert name == "bearing/10.csv"
        break  # with warnings as errors, a program that nobody waits for would fail this test


def test_a_damaged_file_is_rejected(archive: Path) -> None:
    archive.write_bytes(archive.read_bytes().replace(b"two", b"twa", 1))
    whole = SevenZip(archive)
    with pytest.raises(UserError, match=r"bearing/2\.csv is damaged"):
        list(whole.read())


@pytest.mark.parametrize("content", [b"", b"this is not an archive", packed(FILES)[:60]])
def test_what_is_not_an_archive_is_named(archive: Path, content: bytes) -> None:
    archive.write_bytes(content)
    with pytest.raises(UserError, match=r"7-Zip cannot read .*trial\.rar"):
        SevenZip(archive)


@pytest.mark.parametrize("name", ["../../evil.csv", "/etc/evil.csv", "a/../../evil.csv", "..\\..\\evil.csv"])
def test_an_archive_with_a_name_that_leaves_its_folder_is_rejected(tmp_path: Path, name: str) -> None:
    path = tmp_path / "trial.rar"
    path.write_bytes(packed({"1.csv": b"one", name: b"evil"}))
    with ZipFile(path) as whole, pytest.raises(UserError, match="leaves its folder"):
        files_in(whole)
    with pytest.raises(UserError, match="leaves its folder"):
        SevenZip(path)
    assert [file.name for file in tmp_path.parent.rglob("evil.csv")] == []


def test_without_the_program_the_extras_are_named(archive: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def nothing(name: str) -> None:
        """What Python says of a package that is not installed."""

    monkeypatch.setattr(_archives, "find_spec", nothing)
    with pytest.raises(ModuleNotFoundError) as caught:
        SevenZip(archive)
    assert caught.value.name == "py7zz"
