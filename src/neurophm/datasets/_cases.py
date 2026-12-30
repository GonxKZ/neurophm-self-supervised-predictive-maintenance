"""From the tables of a dataset to the histories and cases that the models learn from and are scored with."""

from collections.abc import Iterable, Mapping, Sequence

import numpy as np
import polars as pl

from neurophm.config import UserError
from neurophm.contracts.arrays import Double
from neurophm.contracts.health import HealthRules
from neurophm.contracts.trajectories import Case, Ending, History
from neurophm.datasets._features import Features
from neurophm.datasets._store import Store
from neurophm.health.features import mean_of_known
from neurophm.health.onset import find_onsets
from neurophm.health.trajectory import build_trajectory


def make_history(
    store: Store, bearing: str, indicators: Features, *more: Features, channels: Sequence[str] | None = None
) -> History:
    """The valid records of a bearing. Inputs are the means over the channels; RMS comes from the indicators."""
    records = _records(store, bearing)
    there = list(dict.fromkeys(records["channels"].explode()))
    chosen = there if channels is None else list(channels)
    for channel in chosen:
        if channel not in there:
            raise UserError(f"{bearing} has no channel '{channel}'; it has {', '.join(there)}")
    names = tuple(name for features in (indicators, *more) for name in features.names)
    if len(set(names)) != len(names):
        raise ValueError(f"{bearing}: the tables of features have the same column twice")
    inputs = [mean_of_known(_values(features, features.names, records, chosen)) for features in (indicators, *more)]
    speed = records["speed_hz"]
    return History(
        bearing=bearing,
        condition=records["condition"][0],
        minutes=records["minute"].to_numpy(),
        rms=_values(indicators, ["rms"], records, chosen)[:, :, 0],
        inputs=np.concatenate(inputs, axis=1).astype(np.float32),
        names=names,
        speed_hz=None if speed.is_null().all() else speed.to_numpy(),
    )


def make_cases(
    store: Store,
    names: Iterable[str],
    rules: HealthRules,
    indicators: Features,
    *more: Features,
    cuts: Mapping[str, float] | None = None,
    channels: Sequence[str] | None = None,
    relative: bool = True,
) -> list[Case]:
    """`cuts` are `Splits.cuts` for the bearings whose ending is hidden: nothing of a case comes from later records."""
    cases: list[Case] = []
    for bearing in store.bearings(names):
        history = make_history(store, bearing, indicators, *more, channels=channels)
        ending = _ending(store, bearing)
        if cuts is not None and bearing in cuts:
            begin = float(history.minutes[0])
            last = begin + cuts[bearing] * (ending.minute - begin)
            history = history.until(int((history.minutes <= last).sum()))
            ending = Ending(float(history.minutes[-1]), failed=False)
        rule = rules.of(bearing)
        cases.append(Case(build_trajectory(history, rule, relative=relative), ending, find_onsets(history, rule)))
    return cases


def _records(store: Store, bearing: str) -> pl.DataFrame:
    records = store.table.filter(pl.col("valid") & (pl.col("bearing") == bearing)).sort("index")
    if records.is_empty():
        raise UserError(f"{store.dataset} has no valid record of '{bearing}'")
    return records


def _values(features: Features, names: Sequence[str], records: pl.DataFrame, channels: Sequence[str]) -> Double:
    """[records, channels, names] NaN where the record does not have that channel."""
    wanted = records.select("bearing", "index").join(pl.DataFrame({"channel": channels}), how="cross")
    found = wanted.join(features.table, on=["bearing", "index", "channel"], how="left", maintain_order="left")
    values = found.select(names).to_numpy().astype(np.float64)
    return values.reshape(len(records), len(channels), len(names))


def _ending(store: Store, bearing: str) -> Ending:
    last = _records(store, bearing).row(-1, named=True)
    if last["remaining_minutes"] is None or last["failed"] is None:
        raise UserError(f"{bearing} was not followed until it stopped, so it has no remaining life")
    return Ending(last["minute"] + last["remaining_minutes"], last["failed"])
