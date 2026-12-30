"""The command line, used the way a person or a script does."""

from pathlib import Path

import pytest

from neurophm.cli import main
from neurophm.commands import components
from neurophm.config import UserError
from support import without_extras

RUN = "from neurophm.cli import main; sys.exit(main(sys.argv[1:]))"
DEMO = Path(__file__).parent.parent / "configs" / "demo.toml"


def test_the_help_lists_the_commands_without_loading_pytorch() -> None:
    done = without_extras(RUN, "--help")
    assert done.returncode == 0, done.stderr
    assert "components" in done.stdout


def test_a_command_that_needs_the_extras_says_so() -> None:
    done = without_extras(RUN, "experiment", str(DEMO))
    assert done.returncode == 1
    assert done.stderr.endswith("is not installed; it comes with the extras 'research' and 'cpu' or 'cuda'\n")
    assert done.stderr.count("\n") == 1


def test_a_broken_import_inside_the_package_is_not_blamed_on_the_extras(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(_: object) -> int:
        raise ModuleNotFoundError("No module named 'neurophm.nothing'", name="neurophm.nothing")

    monkeypatch.setattr(components, "run", fail)
    with pytest.raises(ModuleNotFoundError):
        main(["components", "networks"])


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
