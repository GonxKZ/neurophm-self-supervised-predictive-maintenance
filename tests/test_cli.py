"""The command line, used the way a person or a script does."""

import subprocess
import sys

import pytest

from neurophm.cli import main
from neurophm.commands import components
from neurophm.config import UserError

WITHOUT_THE_HEAVY_LIBRARIES = """
import sys
sys.modules.update(torch=None, polars=None, sklearn=None)  # any import of them fails from here on
from neurophm.cli import main
main(sys.argv[1:])
"""


def test_the_help_lists_the_commands_without_loading_pytorch() -> None:
    order = [sys.executable, "-c", WITHOUT_THE_HEAVY_LIBRARIES, "--help"]
    done = subprocess.run(order, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    assert "components" in done.stdout


def test_the_command_components_lists_the_names_that_a_file_can_use(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["components", "objectives"]) == 0
    assert {"latent_forecast", "masked_autoencoder"} <= set(capsys.readouterr().out.split())


def test_a_mistake_of_the_user_is_a_message_and_not_a_traceback(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(_: object) -> int:
        raise UserError("nothing here")

    monkeypatch.setattr(components, "run", fail)
    assert main(["components", "networks"]) == 1
    captured = capsys.readouterr()
    assert captured.err == "neurophm: nothing here\n"
    assert not captured.out
