"""Who may need whom. Training and service share the signal and the health rule, and the service has no PyTorch."""

import pytest

from support import without_extras

LOAD = """
import pkgutil
from importlib import import_module

package = import_module(f"neurophm.{sys.argv[1]}")
for module in pkgutil.iter_modules(package.__path__):
    import_module(f"{package.__name__}.{module.name}")
print(*{name.split(".")[1] for name in sys.modules if name.startswith("neurophm.")})
"""


@pytest.mark.parametrize(
    ("folder", "needs"),
    [
        ("signal", {"config", "contracts"}),
        ("health", {"config", "contracts"}),
        ("serving", {"config", "contracts", "files", "health", "signal", "uncertainty"}),
    ],
)
def test_a_folder_needs_nothing_else(folder: str, needs: set[str]) -> None:
    """Counting what its imports import in turn."""
    done = without_extras(LOAD, folder)
    assert done.returncode == 0, done.stderr
    assert set(done.stdout.split()) <= {folder, *needs}
