"""Finds components by the name of their module, so that adding one never touches a shared file.

`neurophm/networks/tcn.py` is the network "tcn". Every component module defines `Params`, a `Strict` model
with its own parameters, and `build(params, ...)`. Modules whose name starts with "_" or is "base" are not components.
"""

import importlib
import pkgutil
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, cast

from pydantic import BaseModel, JsonValue, ValidationError

from neurophm.config import Choice, UserError, explain

type Kind = Literal["networks", "objectives", "life", "classifiers", "detectors", "datasets", "experiments", "commands"]
_NAME = re.compile(r"[a-z][a-z0-9_]*")


@dataclass(frozen=True, slots=True)
class Of:
    """Says which kind of component a parameter names: `network: Annotated[Choice, Of("networks")]`.

    It also works with several of them: `tuple[Choice, ...]`, or `dict[str, Choice]` with a label for each one.
    """

    kind: Kind


def available(kind: Kind) -> list[str]:
    package = importlib.import_module(f"neurophm.{kind}")
    names = (module.name for module in pkgutil.iter_modules(package.__path__) if not module.ispkg)
    return sorted(name for name in names if not name.startswith("_") and name != "base")


def load(kind: Kind, name: str) -> object:
    """Imports one component. Names come from files and users, so nothing outside the list is ever imported."""
    if not _NAME.fullmatch(name) or name not in available(kind):
        raise UserError(f"unknown {kind} '{name}'; available: {', '.join(available(kind))}")
    return importlib.import_module(f"neurophm.{kind}.{name}")


def _check(kind: Kind, choice: Choice) -> tuple[object, BaseModel]:
    module = load(kind, choice.name)
    params: type[BaseModel] = getattr(module, "Params")  # noqa: B009 - the module type has no such attribute
    try:
        return module, params.model_validate(choice.params)
    except ValidationError as error:
        raise UserError(f"{kind}/{choice.name}: {explain(error)}") from error


def create[T](kind: Kind, choice: Choice, expected: type[T], /, **context: object) -> T:
    """Validates the parameters and builds the component, checking that it honours its contract."""
    module, params = _check(kind, choice)
    built: object = getattr(module, "build")(params, **context)  # noqa: B009
    if not isinstance(built, expected):
        raise TypeError(f"{kind}/{choice.name} built a {type(built).__name__}, not a {expected.__name__}")
    return built


def resolve(kind: Kind, choice: Choice) -> Choice:
    """The same choice with every default written down, also those of the components it names.

    run.json keeps the result. It fails before anything runs if a nested name or parameter is wrong.
    """
    _, params = _check(kind, choice)
    values: dict[str, JsonValue] = params.model_dump(mode="json")
    for name, field in type(params).model_fields.items():
        for mark in field.metadata:
            if isinstance(mark, Of):
                values[name] = _resolved(mark.kind, getattr(params, name))
    return Choice(name=choice.name, params=values)


def _resolved(kind: Kind, value: object) -> JsonValue:
    match value:
        case Choice():
            return resolve(kind, value).model_dump(mode="json")
        case Mapping():
            choices = cast("Mapping[str, Choice]", value)
            return {label: _resolved(kind, choice) for label, choice in choices.items()}
        case tuple():
            return [_resolved(kind, choice) for choice in cast("Sequence[Choice]", value)]
        case None:
            return None
        case _:
            raise TypeError(f"`Of` marks a {type(value).__name__}, not a component")
