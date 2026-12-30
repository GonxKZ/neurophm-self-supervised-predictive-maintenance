"""The model that the service loads: one directory with `manifest.json` and the files it lists."""

from typing import Annotated, Literal, Self

from pydantic import AwareDatetime, Field, model_validator

from neurophm.config import Strict
from neurophm.contracts.faults import Label
from neurophm.contracts.health import HealthRule, Positive
from neurophm.contracts.runs import Sha256

type Miscoverage = Annotated[float, Field(gt=0, lt=1)]


class LinearHead(Strict):
    """weights @ ((x - centre) / scale) + bias, where x is the named columns of the last row.

    With `relative`, the columns are those of a `Trajectory` (measured against the healthy start) and the ones of
    `neurophm.health.features`. Without it, those of a `History`: a diagnosis can be learnt from single recordings.
    """

    kind: Literal["linear"] = "linear"
    columns: Annotated[tuple[str, ...], Field(min_length=1)]
    relative: bool = True
    centre: tuple[float, ...]
    scale: tuple[Positive, ...]
    weights: tuple[tuple[float, ...], ...]  # [outputs][inputs]
    bias: Annotated[tuple[float, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def _shapes(self) -> Self:
        inputs = {len(row) for row in self.weights} | {len(self.columns), len(self.centre), len(self.scale)}
        if len(inputs) != 1 or len(self.weights) != len(self.bias):
            raise ValueError("the sizes of the head do not match")
        return self


class EncoderPart(Strict):
    """An ONNX file that turns windows [batch, 1, window], each divided by its RMS, into vectors [batch, width].

    The mean vector of a record adds the columns v000, v001, ... to its indicators.
    """

    file: str
    window: Annotated[int, Field(ge=64)]
    rate_hz: Positive
    width: Annotated[int, Field(ge=1)]


class AnomalyPart(Strict):
    head: LinearHead
    prevalence: Annotated[float, Field(gt=0, lt=1)]  # share of damaged records in the calibration set


class DiagnosisPart(Strict):
    head: LinearHead
    labels: tuple[Label, ...]
    threshold: float  # a label enters the set if 1 - probability does not exceed it
    miscoverage: Miscoverage


class LifeMember(Strict):
    """A model and the bearings it did not see, each with the margin by which it overestimated their life."""

    head: LinearHead
    margins: tuple[float, ...]  # without the bearings that never had `reaction_minutes` left after their alarm


class LifePart(Strict):
    point: LinearHead  # quantiles 0.1, 0.5 and 0.9 of log(1 + minutes)
    members: tuple[LifeMember, ...]
    miscoverage: Miscoverage
    reaction_minutes: Positive  # the bound promises nothing once less than this is left

    @model_validator(mode="after")
    def _reads_a_trajectory(self) -> Self:
        if len(self.point.bias) != 3:
            raise ValueError("the head of the remaining life gives three quantiles")
        if not all(head.relative for head in (self.point, *(member.head for member in self.members))):
            raise ValueError("the heads of the remaining life read columns relative to the healthy start")
        return self


class Domain(Strict):
    """Checkable facts about the data the model saw. Outside them the answer is `out_of_domain`.

    `assess` compares the speed, the only one that a history has. The other two belong to the signal: whoever reads it
    and makes the history has to compare them, and so far nobody does.
    """

    least_rate_hz: Positive
    least_seconds: Positive
    speed_hz: tuple[float, float] | None = None


class SelfTest(Strict):
    """A stored history and its expected answer. The service does not start if it gets another one."""

    history: str
    expected: str


class Manifest(Strict):
    schema_version: Literal[1] = 1
    name: str
    version: str
    created_at: AwareDatetime
    licence: str
    trained_on: tuple[str, ...]
    signal_version: Sha256
    health: HealthRule  # with the distance between rows and the correction for speed
    domain: Domain
    encoder: EncoderPart | None = None
    anomaly: AnomalyPart | None = None
    diagnosis: DiagnosisPart | None = None
    life: LifePart | None = None
    files: dict[str, Sha256]
    self_test: SelfTest
