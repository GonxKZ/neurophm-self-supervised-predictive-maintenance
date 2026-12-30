"""Brings the original files of a dataset and checks that they are the published ones.

The servers cut the connection, fail for a while or answer with something else. So each file grows under another name,
goes on where it was cut and only takes its own name when its SHA-256 is the expected one.
"""

import logging
import re
import shutil
import time
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from http import HTTPStatus
from http.client import HTTPException, HTTPResponse
from pathlib import Path
from typing import cast
from urllib.error import HTTPError
from urllib.request import (
    HTTPDefaultErrorHandler,
    HTTPErrorProcessor,
    HTTPHandler,
    HTTPRedirectHandler,
    HTTPSHandler,
    OpenerDirector,
    ProxyHandler,
    Request,
    UnknownHandler,
)

from pydantic import TypeAdapter

from neurophm.config import UserError
from neurophm.contracts.datasets import RemoteFile
from neurophm.datasets._archives import inside
from neurophm.files import sha256_of

_log = logging.getLogger(__name__)

_ATTEMPTS = 6  # in a row that bring nothing
_SILENCE = 60.0  # seconds without an answer
_PIECE = 1 << 20
_PASSING = {HTTPStatus.REQUEST_TIMEOUT, HTTPStatus.TOO_EARLY, HTTPStatus.TOO_MANY_REQUESTS}
_MEDIAFIRE = "https://www.mediafire.com/file/"
_DIRECT = re.compile(r"https://download\d*\.mediafire\.com/[^\"'\s]+")


def listed(name: str) -> tuple[RemoteFile, ...]:
    """The files of a dataset that has many of them, from a list that comes with the package."""
    return TypeAdapter(tuple[RemoteFile, ...]).validate_json(Path(__file__).with_name(name).read_bytes())


@contextmanager
def writing_in(folder: Path) -> Generator[None]:
    """Whoever runs the order can do something about a full disk, one that is not mounted or a folder of another."""
    try:
        yield
    except OSError as error:
        raise UserError(f"{folder}: {error}") from error


def download(files: Sequence[RemoteFile], folder: Path, pause: Callable[[float], None] = time.sleep) -> None:
    """Leaves every file in the folder, and the ones that are already there are only checked."""
    places = [(file, folder / inside(file.name)) for file in files]
    with writing_in(folder):
        missing = [(file, place) for file, place in places if _difference(file, place)]
        _log.info("%d of %d files are already there", len(files) - len(missing), len(files))
        folder.mkdir(parents=True, exist_ok=True)
        left = sum(file.bytes - _size(_partial(place)) for file, place in missing)
        free = shutil.disk_usage(folder).free
        if left > free:
            raise UserError(f"{folder} needs {left / 1e9:.1f} GB more, and only {free / 1e9:.1f} GB are free")
        for file, place in missing:
            _bring(file, place, pause)


def check(files: Sequence[RemoteFile], folder: Path) -> None:
    """Fails unless every file is there and is the published one. Nobody opens any of them before."""
    places = [(file, folder / inside(file.name)) for file in files]
    for _, place in places:
        if not place.is_file():
            raise UserError(f"{place} does not exist; `neurophm download` brings it, and --from reads another folder")
    for file, place in places:
        if problem := _difference(file, place):
            raise UserError(f"{place} is not the published file: {problem}")


def _difference(file: RemoteFile, place: Path) -> str | None:
    if not place.is_file():
        return "it does not exist"
    if _size(place) != file.bytes:
        return f"it has {_size(place)} bytes instead of {file.bytes}"
    if (found := sha256_of(place)) != file.sha256:
        return f"its SHA-256 is {found} instead of {file.sha256}"
    return None


def _bring(file: RemoteFile, place: Path, pause: Callable[[float], None]) -> None:
    partial = _partial(place)
    partial.parent.mkdir(parents=True, exist_ok=True)
    failures = 0
    while (have := _size(partial)) < file.bytes:
        reason = _go_on(file, partial)
        if _size(partial) > have:  # it was cut, but it moves
            failures = 0
            continue
        failures += 1
        if failures == _ATTEMPTS:
            raise UserError(
                f"{file.name}: {reason}. What has come is kept: repeat the order to go on with it, "
                f"or save {file.url} by hand in {place.parent}"
            )
        _log.info("%s: %s; asking again", file.name, reason)
        pause(2.0**failures)
    if problem := _difference(file, partial):
        partial.unlink()
        raise UserError(f"{file.name} is not the published file: {problem}. It has not been kept")
    partial.replace(place)
    _log.info("%s is complete and its fingerprint is right", file.name)


def _go_on(file: RemoteFile, partial: Path) -> str:
    """Asks once for what is missing and says why it could not get all of it."""
    try:
        with _open(_address(file.url), _size(partial)) as answer:
            _receive(file, answer, partial)
    except HTTPError as error:
        with error:
            if error.code < 500 and error.code not in _PASSING:  # asking again would change nothing
                raise UserError(f"{file.name}: {file.url} answers {error}") from error
            return str(error)
    except PermissionError:
        raise  # it is this disk, and not the server
    except (OSError, HTTPException) as error:
        return str(error) or type(error).__name__
    return "the connection was cut"


def _receive(file: RemoteFile, answer: HTTPResponse, partial: Path) -> None:
    have = _size(partial) if answer.status == HTTPStatus.PARTIAL_CONTENT else 0  # the others send it from the beginning
    length = answer.headers["Content-Length"]
    if length is not None and have + int(length) != file.bytes:
        raise ConnectionError(f"the server offers {have + int(length)} bytes instead of {file.bytes}")
    told = time.monotonic()
    with partial.open("ab" if have else "wb") as output:
        while have < file.bytes and (piece := answer.read(min(_PIECE, file.bytes - have))):
            output.write(piece)
            have += len(piece)
            if time.monotonic() - told > 10:
                told = time.monotonic()
                _log.info("%s: %d of %d MB", file.name, have // 10**6, file.bytes // 10**6)


def _address(url: str) -> str:
    """MediaFire hides the address of each file in a page, and changes it in every visit."""
    if not url.startswith(_MEDIAFIRE):
        return url
    with _open(url) as page:
        found = _DIRECT.search(page.read(_PIECE).decode(errors="replace"))
    if found is None:
        raise ConnectionError("the page of the file on MediaFire does not have its address")
    return found[0]


def _open(url: str, begin: int = 0) -> HTTPResponse:
    headers = {"Range": f"bytes={begin}-"} if begin else {}
    request = Request(url, headers=headers)  # noqa: S310 - `_WEB` only knows http and https
    return cast("HTTPResponse", _WEB.open(request, timeout=_SILENCE))


def _web() -> OpenerDirector:
    """What `urlopen` uses, without the parts that read `file:` and `ftp:` addresses."""
    opener = OpenerDirector()
    for handler in (
        ProxyHandler,
        UnknownHandler,
        HTTPHandler,
        HTTPSHandler,
        HTTPDefaultErrorHandler,
        HTTPRedirectHandler,
        HTTPErrorProcessor,
    ):
        opener.add_handler(handler())
    opener.addheaders = [("User-Agent", "Mozilla/5.0 (compatible; dataset-download)")]
    return opener


_WEB = _web()


def _partial(place: Path) -> Path:
    return place.with_name(f"{place.name}.partial")


def _size(path: Path) -> int:
    return path.stat().st_size if path.exists() else 0
