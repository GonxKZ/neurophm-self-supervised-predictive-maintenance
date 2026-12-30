"""Every component that a file can name keeps the contract of its folder, also the ones that are added later.

A new module in one of the folders is tested here without touching this file: it has to be built with its default
values and to do what its contract says.
"""

import argparse
import types
from collections.abc import Callable, Iterator
from inspect import signature
from pathlib import Path
from typing import Annotated, TypeAliasType, get_args

import pytest
import torch
from pydantic import BaseModel, Field, JsonValue

from neurophm import components
from neurophm.components import Kind, Of, available, create, load, resolve
from neurophm.config import Choice, Strict, UserError, fingerprint, read_toml
from neurophm.contracts.datasets import DatasetSource, RemoteFile
from neurophm.contracts.detection import DetectorEstimator
from neurophm.contracts.faults import ClassifierEstimator
from neurophm.contracts.life import LifeEstimator
from neurophm.contracts.nn import Batch, Encoder, Objective, Pairing, TokenEncoder
from neurophm.contracts.runs import Experiment, ExperimentFile

KINDS: tuple[Kind, ...] = get_args(Kind.__value__)
CONFIGURATIONS = Path(__file__).parent.parent / "configs"
PROTOCOLS: dict[Kind, type] = {
    "life": LifeEstimator,
    "classifiers": ClassifierEstimator,
    "detectors": DetectorEstimator,
    "datasets": DatasetSource,
    "experiments": Experiment,
}


def check(kind: Kind, name: str) -> None:
    """Fails if a component does not keep its contract when it is built with its default values."""
    module = load(kind, name)
    assert module.__doc__, "a module says in one sentence what it is"
    if kind == "commands":
        check_command(module)
        return
    params = vars(module)["Params"]
    assert issubclass(params, Strict), "Params has to reject unknown keys"
    assert not choices_without_kind(params), "a parameter that names a component says its kind with `Of`"
    match kind:
        case "networks":
            check_network(name)
        case "objectives":
            check_objective(name)
        case _:
            built = create(kind, Choice(name=name), object)
            check_protocol(built, PROTOCOLS[kind])
            if isinstance(built, DatasetSource):
                assert built.info.name == name.replace("_", "-")
                assert all(isinstance(file, RemoteFile) for file in built.files())


def check_command(module: object) -> None:
    content = vars(module)
    assert content["HELP"]
    content["configure"](argparse.ArgumentParser())
    assert list(signature(content["run"]).parameters) == ["args"]


def check_protocol(built: object, protocol: type) -> None:
    """`isinstance` only looks at the names; the callers pass the arguments by name too."""
    assert isinstance(built, protocol), f"a {type(built).__name__} is not a {protocol.__name__}"
    for name, method in vars(protocol).items():
        if callable(method) and not name.startswith("_"):
            expected = list(signature(method).parameters)[1:]
            assert list(signature(getattr(built, name)).parameters) == expected, f"arguments of `{name}`"


def check_network(name: str) -> None:
    encoder = create("networks", Choice(name=name), Encoder, inputs=1, length=2560)
    assert (encoder.inputs, encoder.length) == (1, 2560)
    x = torch.randn(2, 1, 2560)
    vectors = encoder(x)
    assert vectors.shape == (2, encoder.width)
    assert vectors.isfinite().all()
    if isinstance(encoder, TokenEncoder):
        tokens = encoder.embed(encoder.patches(x)) + encoder.positions
        assert encoder.encode(tokens[:, :3]).shape == (2, 3, encoder.width)


def check_objective(name: str) -> None:
    """With small windows and two bearings. `target` holds 0 and 1, which are both a class and a logarithm."""
    small: dict[str, JsonValue] = {"patch": 16, "width": 16, "depth": 1}
    encoder = create("networks", Choice(name="patch_transformer", params=small), Encoder, inputs=1, length=64)
    objective = create("objectives", Choice(name=name), Objective, encoder=encoder)
    assert objective.encoder is encoder
    assert objective.pairing in Pairing
    generator = torch.Generator().manual_seed(0)
    batch = Batch(
        x=torch.randn(8, 1, 64, generator=generator),
        bearing=torch.arange(8) // 4,
        bearings=2,
        y=torch.randn(8, 1, 64, generator=generator),
        gap=torch.rand(8, generator=generator),
        minute=torch.arange(8.0),
        target=(torch.arange(8) % 2).float(),
        known=torch.arange(8) != 3,
    )
    terms = objective.losses(batch, generator)
    assert terms
    for term in terms.values():
        assert term.ndim == 0
        assert term.isfinite()
    torch.stack(list(terms.values())).sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in encoder.parameters()), "the encoder learns"
    objective.after_step(torch.tensor(0.5))


def choices_without_kind(model: type[BaseModel], inside: bool = False) -> list[str]:
    """The parameters that hold a `Choice` and do not say its kind in the only place where `resolve` looks for it."""
    found: list[str] = []
    for name, field in model.model_fields.items():
        marked = not inside and any(isinstance(mark, Of) for mark in field.metadata)
        for part in parts(field.annotation):
            if part is Choice and not marked:
                found.append(f"{model.__name__}.{name}")
            elif isinstance(part, type) and issubclass(part, BaseModel) and part is not Choice:
                found += choices_without_kind(part, inside=True)
    return found


def parts(annotation: object) -> Iterator[object]:
    """Every type inside an annotation: those of a tuple, a dictionary, a union or an alias."""
    if isinstance(annotation, TypeAliasType):
        yield from parts(annotation.__value__)
    elif inner := get_args(annotation):
        for part in inner:
            yield from parts(part)
    else:
        yield annotation


@pytest.mark.parametrize(("kind", "name"), [(kind, name) for kind in KINDS for name in available(kind)])
def test_every_component_keeps_its_contract(kind: Kind, name: str) -> None:
    torch.manual_seed(0)
    check(kind, name)


START = '''"""A component."""
from typing import Annotated
import torch
from neurophm.components import Of
from neurophm.config import Choice, Strict
from neurophm.contracts.nn import Encoder
'''
NARROW = """
class Params(Strict):
    width: int = 8

class Net(Encoder):
    def __init__(self, inputs, length):
        super().__init__()
        self.inputs, self.length, self.width = inputs, length, 8

    def forward(self, x):
        return x[:, 0, :4]

def build(params, inputs, length):
    return Net(inputs, length)
"""
FORGETS_THE_SEED = """
class Params(Strict): ...

class Estimator:
    def fit(self, train): ...

def build(params):
    return Estimator()
"""
HAS_NO_DEFAULT = """
class Params(Strict):
    threshold: float

def build(params): ...
"""
HIDES_A_COMPONENT = """
class Method(Strict):
    model: Annotated[Choice, Of("life")] = Choice(name="rms_line")

class Params(Strict):
    methods: tuple[Method, ...] = ()

class Study:
    def run(self, recorder): ...

def build(params):
    return Study()
"""
IS_SOMETHING_ELSE = """
class Params(Strict): ...

def build(params, encoder):
    return encoder
"""


@pytest.mark.parametrize(
    ("kind", "source", "message"),
    [
        ("networks", NARROW, r"torch\.Size\(\[2, 4\]\)"),
        ("life", FORGETS_THE_SEED, "arguments of `fit`"),
        ("detectors", HAS_NO_DEFAULT, "threshold: Field required"),
        ("experiments", HIDES_A_COMPONENT, "says its kind"),
        ("objectives", IS_SOMETHING_ELSE, "not a Objective"),
    ],
)
def test_a_badly_made_component_is_caught(
    kind: Kind, source: str, message: str, add_component: Callable[[str, str, str], None]
) -> None:
    add_component(kind, "badly_made", START + source)
    assert "badly_made" in available(kind)
    with pytest.raises((AssertionError, TypeError, UserError), match=message):
        check(kind, "badly_made")


def test_names_outside_the_list_are_never_imported() -> None:
    assert {"gru", "patch_transformer"} <= set(available("networks"))
    for name in ("base", "../os", "os", "_x", "GRU"):
        with pytest.raises(UserError, match=r"unknown networks .*; available: .*gru, .*patch_transformer"):
            load("networks", name)


def test_a_wrong_parameter_says_which_component_has_it() -> None:
    with pytest.raises(UserError, match=r"^networks/gru: width: Input should be greater than or equal to 8$"):
        create("networks", Choice(name="gru", params={"width": 1}), Encoder, inputs=1, length=2560)


class Outer(Strict):
    main: Annotated[Choice, Of("networks")]
    others: Annotated[tuple[Choice, ...], Of("life")] = ()
    methods: Annotated[dict[str, Choice], Of("life")] = Field(default_factory=dict[str, Choice])


@pytest.mark.parametrize(
    ("kind", "name", "size"),
    [("networks", "patch_transformer", "width"), ("objectives", "masked_autoencoder", "decoder_width")],
)
def test_a_width_that_the_heads_cannot_share_is_rejected_before_building(kind: Kind, name: str, size: str) -> None:
    resolve(kind, Choice(name=name, params={size: 32}))
    with pytest.raises(UserError, match=f"{kind}/{name}: .*multiple of"):
        resolve(kind, Choice(name=name, params={size: 30}))  # for four heads


def test_the_configuration_that_is_kept_has_every_default(monkeypatch: pytest.MonkeyPatch) -> None:
    module = types.SimpleNamespace(Params=Outer)

    def find(kind: Kind, name: str) -> object:
        return module if kind == "experiments" else load(kind, name)

    monkeypatch.setattr(components, "load", find)
    line: JsonValue = {"name": "rms_line"}
    choice = Choice(name="x", params={"main": {"name": "gru"}, "others": [line], "methods": {"line": line}})
    kept = resolve("experiments", choice)
    whole_line = {"name": "rms_line", "params": {"spread": 1.28}}
    assert kept.params == {
        "main": {"name": "gru", "params": {"frame": 32, "width": 128, "depth": 2}},
        "others": [whole_line],
        "methods": {"line": whole_line},
    }
    assert fingerprint(kept) == fingerprint(resolve("experiments", kept))
    with pytest.raises(UserError, match="networks/gru: wide: Extra inputs"):
        resolve("experiments", Choice(name="x", params={"main": {"name": "gru", "params": {"wide": 3}}}))


def test_every_configuration_is_right_down_to_the_last_component() -> None:
    paths = sorted(CONFIGURATIONS.rglob("*.toml"))
    assert CONFIGURATIONS / "demo.toml" in paths
    for path in paths:
        kept = resolve("experiments", read_toml(path, ExperimentFile).experiment)
        create("experiments", kept, Experiment)
