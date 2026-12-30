"""`neurophm download`: what it brings, what it says of the terms of the data and what it answers when it cannot."""

from collections.abc import Callable, Generator
from pathlib import Path

import pytest

from datasets.local_server import LocalServer, serving
from datasets.toy import CONTENT, add_toy
from neurophm.cli import main


@pytest.fixture
def server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, add_component: Callable[..., None]
) -> Generator[LocalServer]:
    monkeypatch.setenv("NEUROPHM_DATA", str(tmp_path))
    with serving() as server:
        add_toy(add_component, server)
        yield server


def test_the_originals_come_with_their_terms(
    server: LocalServer, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["download", "toy"]) == 0
    folder = tmp_path / "original" / "toy"
    assert capsys.readouterr().out.splitlines() == [
        "Toy bearings",
        "https://example.org/toy",
        "licence: its authors do not state one",
        "cite: Nobody (2026). Toy bearings.",
        str(folder),
    ]
    assert (folder / "toy.bin").read_bytes() == CONTENT
    asked = len(server.asked)
    assert main(["download", "toy"]) == 0
    assert len(server.asked) == asked, "what is already there is not asked for again"


def test_another_file_with_the_same_name_is_rejected(
    server: LocalServer, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    server.files["/toy.bin"] = bytes(len(CONTENT))
    assert main(["download", "toy"]) == 1
    assert "neurophm: toy.bin is not the published file" in capsys.readouterr().err
    assert not list((tmp_path / "original" / "toy").iterdir())


def test_what_is_invented_here_has_nothing_to_download(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["download", "synthetic"]) == 0
    assert "`neurophm convert synthetic` makes it" in capsys.readouterr().out


def test_a_wrong_parameter_is_explained(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["download", "femto", "--param", "source=mars"]) == 1
    assert capsys.readouterr().err == "neurophm: datasets/femto: source: Input should be 'nasa' or 'github'\n"
    with pytest.raises(SystemExit, match="2"):
        main(["download", "femto", "--param", "github"])
    assert "'github' is not NAME=VALUE" in capsys.readouterr().err


def test_an_unknown_dataset_shows_the_ones_there_are(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit, match="2"):
        main(["download", "ims2"])
    message = capsys.readouterr().err
    assert all(name in message for name in ("cmapss", "ims", "paderborn-ldm", "xjtu-sy"))
