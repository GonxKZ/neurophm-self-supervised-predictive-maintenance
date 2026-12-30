"""The rule that decides when a bearing leaves its healthy level. Datasets, evaluation and service share it."""

from typing import Annotated

from pydantic import Field

from neurophm.config import Strict

type Positive = Annotated[float, Field(gt=0)]
type Ratio = Annotated[float, Field(gt=1)]
type Count = Annotated[int, Field(ge=1)]


class HealthRule(Strict):
    """Alarm: the median of the last `smoothing` records exceeds `ratio` times the healthy RMS, `consecutive` times."""

    skip_minutes: Annotated[float, Field(ge=0)] = 0.0  # warm-up at another speed, before the healthy start
    healthy_minutes: Positive = 15.0  # length of the healthy start, in running time
    least_records: Count = 15  # and never fewer records than this
    smoothing: Annotated[int, Field(ge=1, le=1000)] = 5
    ratio: Ratio = 1.5
    consecutive: Count = 5
    stable_ratio: Ratio = 2.0  # a healthy start whose level moves more than this is not a valid reference
    longest_gap_minutes: Positive = 10.0  # a longer pause between records counts as a stop and adds only this much
    step_minutes: Positive = 1.0  # distance between the rows of a trajectory
    speed_exponent: Annotated[float, Field(ge=0, le=4)] = 0.0  # RMS grows as speed to this power; 0: constant speed


class HealthRules(Strict):
    """protocol/health.toml: one rule for all, and the written exceptions."""

    version: Count
    default: HealthRule = HealthRule()
    exceptions: dict[str, HealthRule] = Field(default_factory=dict[str, HealthRule])  # by dataset or by bearing

    def of(self, bearing: str) -> HealthRule:
        """The most specific rule: that of the bearing, that of its dataset or the default one."""
        return self.exceptions.get(bearing) or self.exceptions.get(bearing.split("/", maxsplit=1)[0]) or self.default
