"""What every test shares."""

import os
import sys
from collections.abc import Callable, Generator
from importlib import import_module
from pathlib import Path

import pytest

# Before NumPy and PyTorch are imported. The networks and signals of the tests are tiny, and with more threads they would
# only wait for each other
os.environ.update(dict.fromkeys(("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"), "1"))


@pytest.fixture
def add_component(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[Callable[[str, str, str], None]]:
    """Adds a module to one of the folders of components while a test lasts: kind, name and source."""
    added: list[str] = []

    def add(kind: str, name: str, source: str) -> None:
        folder = tmp_path / "components" / kind
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{name}.py").write_text(source)
        package = import_module(f"neurophm.{kind}")
        monkeypatch.setattr(package, "__path__", [*package.__path__, str(folder)])
        added.append(f"neurophm.{kind}.{name}")

    yield add
    for name in added:
        sys.modules.pop(name, None)
