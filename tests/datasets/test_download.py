"""The original files, brought from a server on this machine that fails in the ways the real ones do."""

import hashlib
import os
import re
import shutil
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path

import pytest

from datasets.local_server import LocalServer, Trouble, serving
from neurophm.config import UserError
from neurophm.contracts.datasets import RemoteFile
from neurophm.datasets import _download
from neurophm.datasets._download import check, download

CONTENT = bytes(range(256)) * 40


@pytest.fixture
def server() -> Generator[LocalServer]:
    with serving() as server:
        server.files["/toy.zip"] = CONTENT
        yield server


@dataclass(frozen=True)
class Usage:
    """What `shutil` says of a disk, as far as anybody here asks."""

    free: int


def published(
    server: LocalServer, name: str = "toy.zip", path: str = "/toy.zip", content: bytes = CONTENT
) -> RemoteFile:
    """What the dataset says about the file, whatever the server has."""
    digest = hashlib.sha256(content).hexdigest()
    return RemoteFile(name=name, url=server.address(path), bytes=len(content), sha256=digest)


def left_in(folder: Path) -> dict[str, bytes]:
    return {str(path.relative_to(folder)): path.read_bytes() for path in folder.rglob("*") if path.is_file()}


def test_a_file_arrives_whole_and_leaves_nothing_else(server: LocalServer, tmp_path: Path) -> None:
    server.files["/healthy"] = b"a healthy bearing"
    healthy = published(server, "1_Healthy/H_1_0.mat", "/healthy", b"a healthy bearing")
    download([published(server), healthy], tmp_path / "toy")
    assert left_in(tmp_path) == {"toy/toy.zip": CONTENT, "toy/1_Healthy/H_1_0.mat": b"a healthy bearing"}


def test_a_download_that_is_cut_goes_on_where_it_was(server: LocalServer, tmp_path: Path) -> None:
    server.troubles = [Trouble(cut_after=4000), Trouble(cut_after=1000)]
    pauses: list[float] = []
    download([published(server)], tmp_path, pauses.append)
    assert left_in(tmp_path) == {"toy.zip": CONTENT}
    assert server.asked == [("/toy.zip", None), ("/toy.zip", "bytes=4000-"), ("/toy.zip", "bytes=5000-")]
    assert not pauses, "each request brought something, so there is nothing to wait for"


def test_what_another_order_left_half_way_is_used(server: LocalServer, tmp_path: Path) -> None:
    (tmp_path / "toy.zip.partial").write_bytes(CONTENT[:7000])
    download([published(server)], tmp_path)
    assert left_in(tmp_path) == {"toy.zip": CONTENT}
    assert server.asked == [("/toy.zip", "bytes=7000-")]


def test_a_redirection_keeps_the_place(server: LocalServer, tmp_path: Path) -> None:
    """data.nasa.gov answers with an address that lasts one hour."""
    server.redirections["/toy.zip"] = "/signed"
    server.files["/signed"] = CONTENT
    (tmp_path / "toy.zip.partial").write_bytes(CONTENT[:7000])
    download([published(server)], tmp_path)
    assert left_in(tmp_path) == {"toy.zip": CONTENT}
    assert server.asked[-1] == ("/signed", "bytes=7000-")


def test_a_server_that_always_sends_the_whole_file_does_not_spoil_it(server: LocalServer, tmp_path: Path) -> None:
    server.knows_ranges = False
    server.troubles = [Trouble(cut_after=4000)]
    download([published(server)], tmp_path)
    assert left_in(tmp_path) == {"toy.zip": CONTENT}


@pytest.mark.parametrize("status", [429, 503])
def test_a_server_that_fails_twice_is_asked_again(server: LocalServer, tmp_path: Path, status: int) -> None:
    server.troubles = [Trouble(status=status), Trouble(status=status)]
    pauses: list[float] = []
    download([published(server)], tmp_path, pauses.append)
    assert left_in(tmp_path) == {"toy.zip": CONTENT}
    assert pauses == [2, 4], "each time it waits longer"


def test_a_server_that_never_recovers_is_left_and_what_came_is_kept(server: LocalServer, tmp_path: Path) -> None:
    server.troubles = [Trouble(cut_after=4000), *[Trouble(status=503)] * 99]
    with pytest.raises(UserError, match=r"toy\.zip: .*503.*repeat the order") as caught:
        download([published(server)], tmp_path, lambda _: None)
    assert server.address("/toy.zip") in str(caught.value), "it can also be saved by hand"
    assert left_in(tmp_path) == {"toy.zip.partial": CONTENT[:4000]}
    assert len(server.asked) == 1 + 6


def test_only_the_failures_in_a_row_count(server: LocalServer, tmp_path: Path) -> None:
    failures = [Trouble(status=503)] * 5
    server.troubles = [*failures, Trouble(cut_after=4000), *failures]
    download([published(server)], tmp_path, lambda _: None)
    assert left_in(tmp_path) == {"toy.zip": CONTENT}


def test_a_server_that_goes_silent_is_asked_again(
    server: LocalServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_download, "_SILENCE", 0.2)
    server.troubles = [Trouble(cut_after=4000, goes_silent=True)]
    download([published(server)], tmp_path, lambda _: None)
    assert left_in(tmp_path) == {"toy.zip": CONTENT}
    assert len(server.asked) > 1


def test_the_server_is_told_nothing_about_who_asks(server: LocalServer, tmp_path: Path) -> None:
    (tmp_path / "toy.zip.partial").write_bytes(CONTENT[:7000])
    download([published(server)], tmp_path)
    (told,) = server.told
    assert told == {
        "Accept-Encoding": "identity",
        "Range": "bytes=7000-",
        "Host": server.address("").removeprefix("http://"),
        "User-Agent": "Mozilla/5.0 (compatible; dataset-download)",
        "Connection": "close",
    }


def test_a_file_that_is_no_longer_there_is_not_asked_for_again(server: LocalServer, tmp_path: Path) -> None:
    with pytest.raises(UserError, match="404"):
        download([published(server, path="/gone")], tmp_path, lambda _: pytest.fail("it waited"))
    assert len(server.asked) == 1


def test_a_file_with_another_fingerprint_is_rejected(server: LocalServer, tmp_path: Path) -> None:
    server.files["/toy.zip"] = b"x" + CONTENT[1:]
    found = hashlib.sha256(server.files["/toy.zip"]).hexdigest()
    with pytest.raises(UserError, match=rf"toy\.zip is not the published file: .*{found}"):
        download([published(server)], tmp_path)
    assert left_in(tmp_path) == {}, "neither the file nor something that the next order could go on with"


@pytest.mark.parametrize("sent", [b"<html>We are working on it</html>", CONTENT + b"more"])
def test_an_answer_of_another_size_is_not_kept(server: LocalServer, tmp_path: Path, sent: bytes) -> None:
    server.files["/toy.zip"] = sent
    with pytest.raises(UserError, match=rf"offers {len(sent)} bytes instead of {len(CONTENT)}"):
        download([published(server)], tmp_path, lambda _: None)
    assert left_in(tmp_path) == {}


def test_an_answer_that_never_ends_is_cut(server: LocalServer, tmp_path: Path) -> None:
    server.files["/toy.zip"] = CONTENT + b"\0" * 5_000_000
    server.troubles = [Trouble(hides_length=True)]
    download([published(server)], tmp_path)
    assert left_in(tmp_path) == {"toy.zip": CONTENT}


def test_what_is_there_is_not_brought_again(server: LocalServer, tmp_path: Path) -> None:
    (tmp_path / "toy.zip").write_bytes(CONTENT)
    download([published(server)], tmp_path)
    assert not server.asked


def test_what_is_there_but_changed_is_replaced(server: LocalServer, tmp_path: Path) -> None:
    (tmp_path / "toy.zip").write_bytes(b"x" + CONTENT[1:])
    download([published(server)], tmp_path)
    assert left_in(tmp_path) == {"toy.zip": CONTENT}


@pytest.mark.parametrize("name", ["../toy.zip", "a/../../toy.zip", "/etc/toy.zip", "..\\toy.zip"])
def test_a_name_that_leaves_the_folder_is_rejected_before_asking(
    server: LocalServer, tmp_path: Path, name: str
) -> None:
    with pytest.raises(UserError, match=re.escape(f"'{name}' leaves its folder")):
        download([published(server), published(server, name)], tmp_path / "toy")
    with pytest.raises(UserError, match="leaves its folder"):
        check([published(server, name)], tmp_path / "toy")
    assert not server.asked
    assert left_in(tmp_path) == {}


def test_only_the_web_is_read(server: LocalServer, tmp_path: Path) -> None:
    secret = tmp_path / "secret"
    secret.write_bytes(CONTENT)
    file = published(server).model_copy(update={"url": secret.as_uri()})
    with pytest.raises(UserError, match="unknown url type: file"):
        download([file], tmp_path / "toy", lambda _: None)
    server.redirections["/toy.zip"] = secret.as_uri()
    with pytest.raises(UserError, match="not allowed"):
        download([published(server)], tmp_path / "toy", lambda _: None)
    assert left_in(tmp_path / "toy") == {}


def test_a_disk_without_room_is_noticed_before_asking(
    server: LocalServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def almost_full(path: Path) -> Usage:
        return Usage(free=len(CONTENT) - 1)

    monkeypatch.setattr(shutil, "disk_usage", almost_full)
    with pytest.raises(UserError, match=r"only 0\.0 GB are free"):
        download([published(server)], tmp_path)
    assert not server.asked
    (tmp_path / "toy.zip.partial").write_bytes(CONTENT[:1])
    download([published(server)], tmp_path)  # one byte less to bring, and it fits


def test_a_folder_that_cannot_be_made_is_named(server: LocalServer, tmp_path: Path) -> None:
    (tmp_path / "toy").write_bytes(b"a file with the name of the folder")
    with pytest.raises(UserError, match=re.escape(str(tmp_path / "toy"))):
        download([published(server)], tmp_path / "toy")
    assert not server.asked


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes everywhere")
def test_a_folder_of_somebody_else_is_not_a_failure_of_the_server(server: LocalServer, tmp_path: Path) -> None:
    folder = tmp_path / "toy"
    folder.mkdir(mode=0o500)
    with pytest.raises(UserError, match=r"Permission denied.*toy\.zip\.partial"):
        download([published(server)], folder, lambda _: pytest.fail("it waited"))


def test_mediafire_gives_the_address_inside_a_page(
    server: LocalServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The address changes in each visit, so it is asked for again after each cut."""
    direct = server.address("/download1523/k3y/toy.zip")
    page = f'<a class="input popsok" aria-label="Download file" href="{direct}" id="downloadButton">'
    server.files |= {"/file/58qg/toy.zip/file": page.encode(), "/download1523/k3y/toy.zip": CONTENT}
    server.troubles = [Trouble(), Trouble(cut_after=4000)]
    monkeypatch.setattr(_download, "_MEDIAFIRE", server.address("/file/"))
    monkeypatch.setattr(_download, "_DIRECT", re.compile(re.escape(server.address("/download")) + r"\d*/[^\"'\s]+"))
    download([published(server, path="/file/58qg/toy.zip/file")], tmp_path)
    assert left_in(tmp_path) == {"toy.zip": CONTENT}
    assert [path.split("/")[1] for path, _ in server.asked] == ["file", "download1523", "file", "download1523"]

    server.files["/file/58qg/toy.zip/file"] = b"<html>This page has changed</html>"
    (tmp_path / "toy.zip").unlink()
    with pytest.raises(UserError, match="MediaFire"):
        download([published(server, path="/file/58qg/toy.zip/file")], tmp_path, lambda _: None)


def test_the_address_of_mediafire_is_found_in_a_page_like_theirs() -> None:
    found = "https://download1523.mediafire.com/a-b_c/58qg5pjkqq5t26r/XJTU-SY_Bearing_Datasets.part01.rar"
    page = f'<a href="https://www.mediafire.com/upgrade">\n<a class="popsok"\n href="{found}"\n id="downloadButton">'
    match = _download._DIRECT.search(page)  # pyright: ignore[reportPrivateUsage]
    assert match is not None
    assert match[0] == found


def test_originals_are_checked_before_anybody_opens_them(server: LocalServer, tmp_path: Path) -> None:
    file = published(server)
    with pytest.raises(UserError, match=r"toy\.zip does not exist.*neurophm download.*--from"):
        check([file], tmp_path)
    (tmp_path / "toy.zip").write_bytes(CONTENT[:-1])
    with pytest.raises(UserError, match=r"toy\.zip is not the published file: it has 10239 bytes instead of 10240"):
        check([file], tmp_path)
    (tmp_path / "toy.zip").write_bytes(b"x" + CONTENT[1:])
    with pytest.raises(UserError, match=r"toy\.zip is not the published file: its SHA-256 is"):
        check([file], tmp_path)
    (tmp_path / "toy.zip").write_bytes(CONTENT)
    check([file], tmp_path)
