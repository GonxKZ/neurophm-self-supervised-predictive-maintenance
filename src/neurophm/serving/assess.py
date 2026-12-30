"""From the history of a bearing to an answer in which each part says whether it can be trusted."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING

import numpy as np

from neurophm import __version__
from neurophm.contracts.arrays import Double
from neurophm.contracts.assessment import (
    Anomaly,
    Assessment,
    Diagnosis,
    QualityReport,
    RemainingLife,
    Status,
    TrendPoint,
    Versions,
)
from neurophm.contracts.bundle import LifePart, LinearHead, Manifest
from neurophm.contracts.life import from_log
from neurophm.contracts.signals import Quality
from neurophm.contracts.trajectories import History, Trajectory
from neurophm.health.alarm import first_alarm, healthy, smooth_sensors, stable_start
from neurophm.health.features import LEVEL_FEATURES, level_features
from neurophm.health.trajectory import build_trajectory, level_of, present, rows_of
from neurophm.uncertainty import cross_bound

if TYPE_CHECKING:
    from neurophm.serving.bundle import Bundle  # it imports this module for the self-test


def apply(head: LinearHead, columns: Mapping[str, Double]) -> Double:
    """[outputs, rows]"""
    for name in head.columns:
        if name not in columns:
            raise ValueError(f"the model needs the column '{name}'")
    values = np.stack([columns[name] for name in head.columns])
    scaled = (values - np.array(head.centre)[:, None]) / np.array(head.scale)[:, None]
    return np.array(head.weights) @ scaled + np.array(head.bias)[:, None]


def assess(
    bundle: "Bundle",
    history: History,
    *,
    installation_id: str,
    acquired_at: Sequence[datetime],
    quality: Quality,
    signal_sha256: str,
) -> Assessment:
    """`history` has the usable records in order and `acquired_at` their times.

    `quality` and `signal_sha256` are those of the signal that asks, which is the last one.
    """
    if not acquired_at or len(acquired_at) != len(history.minutes):
        raise ValueError(f"{len(acquired_at)} times for {len(history.minutes)} records")
    manifest = bundle.manifest
    past = _read(manifest, history, acquired_at)
    life, medians, lows = _remaining(manifest.life, past)
    lost = past.status == "out_of_domain"
    return Assessment(
        installation_id=installation_id,
        acquired_at=acquired_at[-1],
        signal_sha256=signal_sha256,
        quality=QualityReport(
            usable=quality.usable, issues=(*quality.issues, *(("unstable_start",) if past.unstable else ()))
        ),
        anomaly=Anomaly(status=past.status, alarm=past.alarm_since is not None, alarm_since=past.alarm_since),
        diagnosis=Diagnosis(
            status="out_of_domain" if lost else "unknown", reason="this model does not diagnose faults"
        ),
        remaining_life=life,
        trend=tuple(
            TrendPoint(acquired_at=time, health_index=float(10**level), median_h=median, low_h=low)
            for time, level, median, low in zip(past.times, past.levels, medians, lows, strict=True)
            if np.isfinite(level)
        ),
        versions=Versions(
            application=__version__, model=f"{manifest.name} {manifest.version}", signal=manifest.signal_version
        ),
    )


@dataclass(frozen=True, slots=True)
class _Past:
    """What the records say before asking the model."""

    status: Status
    trajectory: Trajectory | None = None
    times: Sequence[datetime] = ()  # of the last record of each row
    levels: Sequence[float] = ()  # [rows] smoothed level of the worst sensor, in log10
    alarm_since: datetime | None = None
    unstable: bool = False


def _read(manifest: Manifest, history: History, acquired_at: Sequence[datetime]) -> _Past:
    rule = manifest.health
    kept: list[int] = np.flatnonzero(present(history)).tolist()
    if not kept:
        return _Past("learning_baseline")
    if rule.speed_exponent and history.speed_hz is None:
        return _Past("out_of_domain")
    times = [acquired_at[record] for record in kept]
    minutes, level = level_of(history, rule)
    start = healthy(minutes, rule)
    if not start.any():  # it is still warming up, which it may do at a speed that the model has not seen
        return _Past("learning_baseline")
    learning = bool(start[-1])
    unstable = not learning and not stable_start(minutes, level, rule)
    status: Status = "ok"
    if not _in_domain(manifest, history, kept[-1]):
        status = "out_of_domain"
    elif learning:
        status = "learning_baseline"
    elif unstable or not np.isfinite(level[-1]).any():
        status = "unknown"
    fired = None if unstable else first_alarm(minutes, level, rule)  # there is nothing to compare with
    rows = rows_of(minutes, rule)
    last = np.flatnonzero(np.diff(rows, append=rows[-1] + 1))
    return _Past(
        status=status,
        trajectory=build_trajectory(history, rule),
        times=[times[record] for record in last.tolist()],
        levels=np.fmax.reduce(smooth_sensors(level, rule.smoothing), axis=1)[last].tolist(),
        alarm_since=None if fired is None else times[fired],
        unstable=unstable,
    )


def _in_domain(manifest: Manifest, history: History, record: int) -> bool:
    """Whether the speed of that record is one that the model has seen. Not knowing it only matters if it is needed."""
    speed = np.nan if history.speed_hz is None else history.speed_hz[record]
    if not np.isfinite(speed):
        return not manifest.health.speed_exponent
    seen = manifest.domain.speed_hz
    return seen is None or bool(seen[0] <= speed <= seen[1])


type _Hours = list[float | None]  # [rows]


def _remaining(part: LifePart | None, past: _Past) -> tuple[RemainingLife, _Hours, _Hours]:
    """The answer for the last row, and the median and the bound of each one for the trend."""
    nothing: _Hours = [None] * len(past.times)
    if past.status != "ok" or past.trajectory is None:
        return RemainingLife(status=past.status), nothing, nothing
    alarm = past.trajectory.alarm
    if alarm is None:
        return RemainingLife(status="no_degradation_yet"), nothing, nothing
    if part is None:
        return RemainingLife(status="unknown"), nothing, nothing
    _, middle, high, bound = (_hours(values, alarm) for values in _predict(part, past.trajectory))
    if middle[-1] is None:
        return RemainingLife(status="unknown"), middle, bound
    promised = bound[-1] is not None
    life = RemainingLife(
        status="ok",
        median_h=middle[-1],
        low_h=bound[-1],
        high_h=high[-1],
        coverage=1 - part.miscoverage if promised else None,
        holds_above_h=part.reaction_minutes / 60 if promised else None,
    )
    return life, middle, bound


def _predict(part: LifePart, trajectory: Trajectory) -> Double:
    """[4, rows] in log(1 + minutes): the three quantiles in order and the bound, which never exceeds the median."""
    columns = {name: trajectory.inputs[:, at].astype(np.float64) for at, name in enumerate(trajectory.names)}
    columns |= dict(zip(LEVEL_FEATURES, level_features(trajectory).T, strict=True))
    quantiles = np.sort(apply(part.point, columns), axis=0)
    margins = np.array([margin for member in part.members for margin in member.margins])
    lows = [apply(member.head, columns)[0] for member in part.members for _ in member.margins]
    bound = cross_bound(np.reshape(lows, (len(margins), quantiles.shape[1])), margins, part.miscoverage)
    return np.vstack([quantiles, np.minimum(bound, quantiles[1])])


def _hours(values: Double, alarm: int) -> _Hours:
    """None before the alarm and where the model promises nothing."""
    hours = from_log(values) / 60
    return [
        float(hour) if row >= alarm and np.isfinite(value) else None
        for row, (hour, value) in enumerate(zip(hours, values, strict=True))
    ]
