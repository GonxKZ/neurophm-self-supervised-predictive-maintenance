"""A small repository with the protocol of this one, and with runs that nobody launched."""

import csv
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path

from neurophm.contracts.runs import Measure, RunRecord
from neurophm.files import sha256_of

ROOT = Path(__file__).parents[2]
FROZEN = "src/neurophm/evaluation/hypotheses.py"


def repository(folder: Path) -> Path:
    shutil.copytree(ROOT / "protocol", folder / "protocol")
    (folder / FROZEN).parent.mkdir(parents=True)
    shutil.copy(ROOT / FROZEN, folder / FROZEN)
    (folder / "docs").mkdir()
    return folder


def publish(
    root: Path,
    run: str,
    measures: Sequence[Measure] = (),
    seeds: Sequence[int] = (0,),
    changes: Mapping[str, object] | None = None,
) -> Path:
    """What `neurophm runs publish` would leave of a finished run. `run` is <topic>/<id>, and `changes` spoil it."""
    values: dict[str, object] = {
        "id": run.split("/")[1],
        "status": "done",
        "command": ("neurophm", "experiment", "configs/invented.toml"),
        "code": {"commit": "a" * 40, "dirty": False, "lock_sha256": "0" * 64, "source_sha256": "0" * 64},
        "config": {},
        "config_sha256": "0" * 64,
        "seeds": tuple(seeds),
        "data": {
            "splits_sha256": sha256_of(root / "protocol" / "splits.toml"),
            "health_sha256": sha256_of(root / "protocol" / "health.toml"),
            "protocol_sha256": sha256_of(root / "protocol" / "PROTOCOL.md"),
            "signal_version": "0" * 64,
        },
        "environment": {
            "python": "3.12.0",
            "cpu": "none",
            "gpu": None,
            "torch": None,
            "cuda": None,
            "precision": "float32",
            "backend": "python",
        },
        "time": {"started_at": "2026-12-30T10:00:00Z", "finished_at": "2026-12-30T10:01:00Z"},
    }
    record = RunRecord.model_validate({**values, **(changes or {})})
    directory = root / "results" / run
    directory.mkdir(parents=True)
    (directory / "run.json").write_text(record.model_dump_json())
    with (directory / "measures.csv").open("w", newline="") as file:
        csv.writer(file, lineterminator="\n").writerows([Measure._fields, *measures])
    return directory
