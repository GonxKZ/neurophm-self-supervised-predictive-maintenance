"""A server on this machine that fails in the ways the real ones do."""

import threading
from collections.abc import Generator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


@dataclass(frozen=True)
class Trouble:
    """What goes wrong with one request."""

    status: int | None = None  # it answers with this error and nothing else
    cut_after: int | None = None  # it closes the connection after so many bytes
    hides_length: bool = False  # it does not say how much it is going to send
    goes_silent: bool = False  # after that, it neither sends anything else nor closes the connection


class LocalServer:
    """Serves `files`, by path, and writes down what it was asked for."""

    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}
        self.redirections: dict[str, str] = {}
        self.troubles: list[Trouble] = []  # one for each request, in order; after them everything goes well
        self.knows_ranges = True  # if not, it always sends the whole file
        self.asked: list[tuple[str, str | None]] = []  # path and range of each request
        self.told: list[dict[str, str]] = []  # and all that it says of whoever asks
        self.closing = threading.Event()
        self._http = ThreadingHTTPServer(("127.0.0.1", 0), _handler(self))

    def address(self, path: str) -> str:
        return f"http://127.0.0.1:{self._http.server_port}{path}"

    @contextmanager
    def running(self) -> Generator[None]:
        thread = threading.Thread(target=self._http.serve_forever, args=(0.01,))
        thread.start()
        try:
            yield
        finally:
            self.closing.set()
            self._http.shutdown()
            self._http.server_close()
            thread.join()


def _handler(server: LocalServer) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            wanted = self.headers.get("Range")
            server.asked.append((self.path, wanted))
            server.told.append(dict(self.headers.items()))
            trouble = server.troubles.pop(0) if server.troubles else Trouble()
            if trouble.status is not None:
                self.send_error(trouble.status)
            elif self.path in server.redirections:
                self.send_response(302)
                self.send_header("Location", server.redirections[self.path])
                self.end_headers()
            elif self.path not in server.files:
                self.send_error(404)
            else:
                self._send(server.files[self.path], wanted if server.knows_ranges else None, trouble)

        def _send(self, content: bytes, wanted: str | None, trouble: Trouble) -> None:
            begin = int(wanted.removeprefix("bytes=").removesuffix("-")) if wanted else 0
            self.send_response(206 if wanted else 200)
            if not trouble.hides_length:
                self.send_header("Content-Length", str(len(content) - begin))
            self.end_headers()
            with suppress(ConnectionError):  # whoever has enough closes the connection
                self.wfile.write(content[begin:][: trouble.cut_after])
            if trouble.goes_silent:
                server.closing.wait()

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002 - its name in the base class
            """The tests look at `asked`."""

    return Handler


@contextmanager
def serving() -> Generator[LocalServer]:
    server = LocalServer()
    with server.running():
        yield server
