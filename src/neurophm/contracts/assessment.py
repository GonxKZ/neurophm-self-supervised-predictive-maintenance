"""The answer of the service. Each part says whether it can be trusted, because usually only some can."""

from typing import Annotated, Literal

from pydantic import AwareDatetime, Field

from neurophm.config import Strict
from neurophm.contracts.faults import Label, Part
from neurophm.contracts.signals import Issue

type Status = Literal["learning_baseline", "no_degradation_yet", "ok", "unknown", "out_of_domain"]
type Probability = Annotated[float, Field(ge=0, le=1)]
type Hours = Annotated[float, Field(ge=0)]


class QualityReport(Strict):
    usable: bool
    issues: tuple[Issue, ...] = ()


class Anomaly(Strict):
    status: Status
    probability: Probability | None = None
    assumed_prevalence: Probability | None = None
    alarm: bool = False
    alarm_since: AwareDatetime | None = None


class Candidate(Strict):
    label: Label
    probability: Probability


class Evidence(Strict):
    """The envelope line that stands out the most, shown even before the alarm. It is not an alarm."""

    part: Part
    line_hz: float
    times_background: float


class Diagnosis(Strict):
    status: Status
    reason: str | None = None
    candidates: tuple[Candidate, ...] = ()  # the set that holds the real one with probability `coverage`
    coverage: Probability | None = None
    evidence: Evidence | None = None


class RemainingLife(Strict):
    """Only `low_h` carries a promise: either less than `holds_above_h` is left, or at least `low_h` is."""

    status: Status
    median_h: Hours | None = None
    low_h: Hours | None = None
    high_h: Hours | None = None
    coverage: Probability | None = None
    holds_above_h: Hours | None = None


class TrendPoint(Strict):
    acquired_at: AwareDatetime
    health_index: float  # smoothed RMS over the healthy RMS; 1 is the healthy start
    probability: Probability | None = None
    median_h: Hours | None = None
    low_h: Hours | None = None


class Versions(Strict):
    application: str
    model: str
    signal: str


class Assessment(Strict):
    installation_id: str
    acquired_at: AwareDatetime
    signal_sha256: str
    quality: QualityReport
    anomaly: Anomaly
    diagnosis: Diagnosis
    remaining_life: RemainingLife
    trend: tuple[TrendPoint, ...]
    versions: Versions
