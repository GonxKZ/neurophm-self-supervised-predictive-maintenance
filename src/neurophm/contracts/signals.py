"""One vibration record, as read from a file or received by the service."""

import math
from dataclasses import dataclass
from typing import Literal

from neurophm.contracts.arrays import Double, Single

type Unit = Literal["g", "V", "unknown"]
type Issue = Literal[
    "non_finite", "flat_channel", "saturated", "short", "isolated_peaks", "missing_channel", "unstable_start"
]


@dataclass(frozen=True, slots=True)
class Signal:
    """The channels of one bearing over the same interval, sampled together."""

    samples: Single  # [channels, samples]; the mean is still there
    rate_hz: float
    channels: tuple[str, ...]  # one name per row; a sensor that is missing has no row
    unit: Unit = "unknown"
    speed_hz: float | None = None  # nominal; the real one is measured in the signal
    load_n: float | None = None

    def __post_init__(self) -> None:
        if self.samples.ndim != 2 or self.samples.shape[0] != len(self.channels):
            raise ValueError(f"expected one row per channel, got {self.samples.shape} for {self.channels}")
        if len(set(self.channels)) != len(self.channels):
            raise ValueError(f"repeated channel names: {self.channels}")
        if not (math.isfinite(self.rate_hz) and self.rate_hz > 0):
            raise ValueError(f"invalid sampling rate: {self.rate_hz}")

    @property
    def seconds(self) -> float:
        return self.samples.shape[1] / self.rate_hz


@dataclass(frozen=True, slots=True)
class Quality:
    """What the checks found. The signal itself is never corrected in silence."""

    usable: bool
    issues: tuple[Issue, ...] = ()


@dataclass(frozen=True, slots=True)
class Orders:
    """How many times per shaft turn a defect strikes in each part of the bearing."""

    outer: float
    inner: float
    ball: float  # twice the ball spin: a ball defect hits both races
    cage: float


@dataclass(frozen=True, slots=True)
class Geometry:
    """Rolling elements, their diameter, the pitch diameter (same unit) and the contact angle."""

    elements: int
    diameter: float
    pitch: float
    contact_deg: float = 0.0

    def orders(self) -> Orders:
        ratio = self.diameter / self.pitch * math.cos(math.radians(self.contact_deg))
        return Orders(
            outer=self.elements * (1 - ratio) / 2,
            inner=self.elements * (1 + ratio) / 2,
            ball=self.pitch / self.diameter * (1 - ratio**2),
            cage=(1 - ratio) / 2,
        )


@dataclass(frozen=True, slots=True)
class Indicators:
    """What the classic methods read from one record: one row per channel, computed from the whole record."""

    values: Double  # [channels, names]; NaN where one does not exist, such as a fault line without geometry
    names: tuple[str, ...]
    speed_hz: float | None  # measured in the signal; None if no shaft peak stands out
