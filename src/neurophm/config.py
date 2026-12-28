"""Typed configuration. A file with an unknown key, a wrong type or a value out of range is rejected."""

import hashlib
import json
import os
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError

type Name = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]*$", max_length=64)]


class UserError(ValueError):
    """Something that whoever runs a command can fix: a wrong key, an unknown name, data that are missing.

    The command line shows its message without a traceback, so the message says what is wrong and where.
    """


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class Choice(Strict):
    """A component by name, with parameters that its own module checks."""

    name: Name
    params: dict[str, JsonValue] = Field(default_factory=dict[str, JsonValue])


def explain(error: ValidationError) -> str:
    """Every problem in one line, with the key that has it: `plan.steps: Input should be greater than 0`."""
    return "; ".join(": ".join(filter(None, [".".join(map(str, e["loc"])), e["msg"]])) for e in error.errors())


def read_toml[T: BaseModel](path: Path, model: type[T]) -> T:
    try:
        return model.model_validate(tomllib.loads(path.read_text(encoding="utf-8")))
    except FileNotFoundError:
        raise UserError(f"{path} does not exist") from None
    except ValidationError as error:
        raise UserError(f"{path}: {explain(error)}") from error
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
        raise UserError(f"{path}: {error}") from error


def fingerprint(value: BaseModel | Mapping[str, JsonValue]) -> str:
    """SHA-256 of the canonical JSON: the same configuration always gives the same value."""
    content = value.model_dump(mode="json") if isinstance(value, BaseModel) else dict(value)
    return hashlib.sha256(json.dumps(content, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def data_folder() -> Path:
    """Converted datasets and what is computed from them: `NEUROPHM_DATA`, or `data` in the current folder."""
    return Path(os.environ.get("NEUROPHM_DATA", "data"))


def runs_folder() -> Path:
    """One folder per run: `NEUROPHM_RUNS`, or `runs` in the current folder."""
    return Path(os.environ.get("NEUROPHM_RUNS", "runs"))
