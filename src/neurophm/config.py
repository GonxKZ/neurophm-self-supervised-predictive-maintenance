"""Typed configuration. A file with an unknown key, a wrong type or a value out of range is rejected."""

import hashlib
import json
import os
import tomllib
from collections.abc import Generator, Mapping
from contextlib import contextmanager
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


def check[T: BaseModel](model: type[T], values: Mapping[str, object]) -> T:
    """The model with those values, among which neither `"1"` nor `true` is a number.

    They are read twice because each reading lets something through. The first one admits those two. The second one, as
    strict JSON, admits a NaN among the parameters that no component has checked yet.
    """
    model.model_validate(values)
    return model.model_validate_json(json.dumps(values), strict=True)


@contextmanager
def explaining(what: Path | str) -> Generator[None]:
    """Whatever goes wrong with it, from its content to the disk that has it, becomes a message that names it."""
    try:
        yield
    except UserError:
        raise
    except FileNotFoundError:
        raise UserError(f"{what} does not exist") from None
    except ValidationError as error:
        raise UserError(f"{what}: {explain(error)}") from error
    except (OSError, ValueError) as error:  # the last one also comes from the encoding and from TOML
        raise UserError(f"{what}: {error}") from error


def read_toml[T: BaseModel](path: Path, model: type[T]) -> T:
    with explaining(path):
        return check(model, tomllib.loads(path.read_text(encoding="utf-8")))


def read_json[T: BaseModel](path: Path, model: type[T]) -> T:
    with explaining(path):
        return model.model_validate_json(path.read_bytes(), strict=True)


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
