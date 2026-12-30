"""An exported model: a folder with `manifest.json`, the files it lists and a history with its expected answer.

Nothing in it is code. A model is only used if its files are the ones that were exported and, on this machine and with
this version of the application, it still gives the answer that it gave then.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Annotated, Self, cast

import numpy as np
from pydantic import AwareDatetime, BaseModel, Field, JsonValue, model_validator

from neurophm.config import Strict, UserError, explaining, read_json
from neurophm.contracts.assessment import Assessment, QualityReport
from neurophm.contracts.bundle import Manifest
from neurophm.contracts.runs import Sha256
from neurophm.contracts.signals import Quality
from neurophm.contracts.trajectories import History
from neurophm.files import replacing, sha256_of
from neurophm.serving.assess import assess
from neurophm.signal.definition import signal_version

_MANIFEST = "manifest.json"
type _Numbers = tuple[float | None, ...]  # JSON has no NaN


@dataclass(frozen=True, slots=True)
class Bundle:
    manifest: Manifest
    folder: Path

    @classmethod
    def load(cls, folder: Path) -> Self:
        """Checks every SHA-256 and the self-test."""
        manifest = read_json(folder / _MANIFEST, Manifest)
        if manifest.signal_version != signal_version():
            raise UserError(f"{folder} was made with another definition of the signal")
        for name, sha256 in manifest.files.items():
            path = _inside(folder, name)
            with explaining(path):
                if not path.is_file():
                    raise UserError(f"{path} does not exist")
                if sha256_of(path) != sha256:
                    raise UserError(f"{path} is not the file that was exported")
        for name in (manifest.self_test.history, manifest.self_test.expected):
            if name not in manifest.files:
                raise UserError(f"{folder / _MANIFEST} does not list {name}")
        for part in ("encoder", "anomaly", "diagnosis"):
            if getattr(manifest, part) is not None:
                raise UserError(f"{folder}: this version cannot use its part '{part}'")
        bundle = cls(manifest, folder)
        example = read_json(folder / manifest.self_test.history, Example)
        expected = read_json(folder / manifest.self_test.expected, Assessment)
        # A model whose numbers overflow gives an answer that the contract rejects, and that is what has to be told
        with explaining(f"the self-test of {folder / _MANIFEST}"), np.errstate(over="ignore", invalid="ignore"):
            for difference in _differences(_comparable(example.answer(bundle)), _comparable(expected)):
                raise UserError(f"the self-test of {folder}: {difference}")
        return bundle


class Example(Strict):
    """Everything that `assess` receives, as text: it is the history of the self-test."""

    installation_id: str
    signal_sha256: Sha256
    quality: QualityReport
    acquired_at: tuple[AwareDatetime, ...]
    bearing: str
    condition: str
    minutes: Annotated[tuple[float, ...], Field(min_length=1)]
    rms: tuple[_Numbers, ...]
    names: tuple[str, ...]
    inputs: tuple[_Numbers, ...]
    speed_hz: _Numbers | None

    @model_validator(mode="after")
    def _is_a_history(self) -> Self:
        for name, rows in (("rms", self.rms), ("inputs", self.inputs)):
            if len({len(row) for row in rows}) > 1:
                raise ValueError(f"'{name}' has rows of different lengths")
        if len(self.acquired_at) != len(self.minutes):
            raise ValueError(f"{len(self.acquired_at)} times for {len(self.minutes)} records")
        self.history()  # it checks the rest
        return self

    @classmethod
    def of(
        cls,
        history: History,
        *,
        installation_id: str,
        acquired_at: Sequence[datetime],
        quality: QualityReport,
        signal_sha256: str,
    ) -> Self:
        return cls(
            installation_id=installation_id,
            signal_sha256=signal_sha256,
            quality=quality,
            acquired_at=tuple(acquired_at),
            bearing=history.bearing,
            condition=history.condition,
            minutes=tuple(history.minutes.tolist()),
            rms=tuple(map(_numbers, history.rms.tolist())),
            names=history.names,
            inputs=tuple(map(_numbers, history.inputs.tolist())),
            speed_hz=None if history.speed_hz is None else _numbers(history.speed_hz.tolist()),
        )

    def history(self) -> History:
        return History(
            bearing=self.bearing,
            condition=self.condition,
            minutes=np.array(self.minutes, dtype=np.float64),
            rms=np.array(self.rms, dtype=np.float64),
            inputs=np.array(self.inputs, dtype=np.float32),
            names=self.names,
            speed_hz=None if self.speed_hz is None else np.array(self.speed_hz, dtype=np.float64),
        )

    def answer(self, bundle: Bundle) -> Assessment:
        return assess(
            bundle,
            self.history(),
            installation_id=self.installation_id,
            acquired_at=self.acquired_at,
            quality=Quality(self.quality.usable, self.quality.issues),
            signal_sha256=self.signal_sha256,
        )


def save_bundle(folder: Path, manifest: Manifest, example: Example) -> Bundle:
    """Writes the self-test and then the manifest with the fingerprints, and reads everything as the service will."""
    answer = example.answer(Bundle(manifest, folder))
    files = dict(manifest.files)
    for name, content in ((manifest.self_test.history, example), (manifest.self_test.expected, answer)):
        _write(folder / name, content)
        files[name] = sha256_of(folder / name)
    _write(folder / _MANIFEST, manifest.model_copy(update={"files": files}))
    return Bundle.load(folder)


def _write(path: Path, content: BaseModel) -> None:
    with replacing(path) as file:
        file.write(content.model_dump_json(indent=2).encode())


def _inside(folder: Path, name: str) -> Path:
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts:
        raise UserError(f"{folder / _MANIFEST} names a file outside its folder: {name}")
    return folder / path


def _numbers(values: Sequence[float]) -> _Numbers:
    return tuple(None if math.isnan(value) else value for value in values)


def _comparable(answer: Assessment) -> JsonValue:
    """Without the version of the application, the only thing that may change from one to another."""
    return cast("JsonValue", answer.model_dump(mode="json", exclude={"versions": {"application"}}))


def _differences(found: JsonValue, expected: JsonValue, where: str = "") -> list[str]:
    """In what the two answers differ. The last digits of a number depend on the processor and do not count."""
    if isinstance(found, dict) and isinstance(expected, dict) and found.keys() == expected.keys():
        return [d for key in found for d in _differences(found[key], expected[key], f"{where}.{key}" if where else key)]
    if isinstance(found, list) and isinstance(expected, list) and len(found) == len(expected):
        pairs = enumerate(zip(found, expected, strict=True))
        return [d for at, (one, other) in pairs for d in _differences(one, other, f"{where}[{at}]")]
    if isinstance(found, float) and isinstance(expected, float) and math.isclose(found, expected, rel_tol=1e-6):
        return []
    return [] if found == expected else [f"{where} is {found}, and it should be {expected}"]
