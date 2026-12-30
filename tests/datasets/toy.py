"""A small dataset with a file to download, for the tests of the orders that a person writes."""

import hashlib
from collections.abc import Callable

from datasets.local_server import LocalServer

CONTENT = bytes(range(240))

_SOURCE = '''"""Two bearings whose signals are the bytes of a file. The machine of the second one ends still."""

import numpy as np

from neurophm.config import Strict
from neurophm.contracts.datasets import DatasetInfo, RemoteFile
from neurophm.datasets._store import pending
from neurophm.datasets._trials import life, shared


class Params(Strict):
    copies: bool = False


class Toy:
    info = DatasetInfo(
        name="toy",
        title="Toy bearings",
        page="https://example.org/toy",
        licence=None,
        publishable=False,
        citation="Nobody (2026). Toy bearings.",
    )

    def __init__(self, params):
        self.params = params

    def geometry(self, bearing):
        return None

    def files(self):
        return (RemoteFile(name="toy.bin", url="{address}", bytes={size}, sha256="{sha256}"),)

    def convert(self, raw, sink):
        (raw / "opened").touch()
        content = np.frombuffer((raw / "toy.bin").read_bytes(), np.uint8).reshape(2, 3, 40, 1)
        for number, name in enumerate(("1", "2")):
            if not pending(sink, name):
                continue
            if name == "2" and (raw / "cut").exists():
                raise KeyboardInterrupt
            row = shared(
                trial=name, bearing=f"toy/{{name}}", condition="", channels=("a",), samples=40, rate_hz=1.0, unit="g"
            )
            digests = [f"{{0 if self.params.copies else number}}{{record}}".zfill(64) for record in range(3)]
            rows = life(row, np.arange(3.0), digests, failed=True, stopped=(2,) if name == "2" else ())
            sink.trial(name, content[number].astype(np.float32), rows)


def build(params):
    return Toy(params)
'''


def add_toy(add_component: Callable[[str, str, str], None], server: LocalServer) -> None:
    """Its file is in the server, and it says the right size and fingerprint."""
    server.files["/toy.bin"] = CONTENT
    digest = hashlib.sha256(CONTENT).hexdigest()
    add_component(
        "datasets", "toy", _SOURCE.format(address=server.address("/toy.bin"), size=len(CONTENT), sha256=digest)
    )
