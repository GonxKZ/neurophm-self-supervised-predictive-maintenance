"""ONNX Runtime tells its makers where and how it is used unless a variable is set before it is imported."""

import os
import subprocess
import sys
from pathlib import Path

SWITCH = "ORT_DISABLE_TELEMETRY"


def run(code: str, **variables: str) -> str:
    """In another process, because the library reads the variable only once, and without the one of this process."""
    clean = {name: value for name, value in os.environ.items() if name not in (SWITCH, "XDG_CACHE_HOME")}
    order = [sys.executable, "-c", code]
    return subprocess.run(order, env=clean | variables, stdout=subprocess.PIPE, text=True, check=True).stdout.strip()


def test_onnx_runtime_reports_nothing_after_importing_the_package(tmp_path: Path) -> None:
    """When it reports, it first gives the computer a number and leaves it in the personal folder."""
    run("import neurophm, onnxruntime", HOME=str(tmp_path))
    assert list(tmp_path.rglob("*")) == []


def test_a_variable_that_somebody_has_already_set_is_respected() -> None:
    show = f"import neurophm, os; print(os.environ['{SWITCH}'])"
    assert run(show) == "1"
    assert run(show, **{SWITCH: "0"}) == "0"
