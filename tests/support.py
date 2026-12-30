"""Bearings made of numbers, some of them random, small converted datasets and an install without the extras."""

import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from neurophm.contracts.datasets import RecordRow
from neurophm.contracts.health import HealthRule
from neurophm.contracts.trajectories import Case, Ending, History
from neurophm.datasets._store import Store, StoreWriter
from neurophm.health.clock import running_minutes
from neurophm.health.onset import find_onsets
from neurophm.health.trajectory import build_trajectory


def wearing(name: str = "toy/0", life: int = 100, start: int = 52, every: float = 1.0) -> History:
    """A flat level until minute `start` and then a straight line up to ten times the healthy one.

    Two sensors, `life` records and `every` minutes between them.
    """
    minutes = np.arange(life, dtype=np.float64) * every
    level = np.maximum(0.0, (minutes - start) / (life * every - start))
    rms = 0.1 * 10 ** np.column_stack([level, level])
    return History(name, "a", minutes, rms, np.log10(rms).astype(np.float32), ("h", "v"))


def case(name: str = "toy/0", life: int = 100, start: int = 52, rule: HealthRule | None = None) -> Case:
    """The same bearing, stopped by its failure."""
    rule = rule or HealthRule()
    past = wearing(name, life, start)
    ending = Ending(float(past.minutes[-1]), failed=True)
    return Case(build_trajectory(past, rule), ending, find_onsets(past, rule))


@st.composite
def rules(draw: st.DrawFn) -> HealthRule:
    return HealthRule(
        skip_minutes=draw(st.sampled_from([0.0, 0.0, 3.0])),
        healthy_minutes=draw(st.sampled_from([1.0, 5.0, 15.0])),
        least_records=draw(st.integers(1, 8)),
        smoothing=draw(st.sampled_from([1, 3, 5])),
        consecutive=draw(st.sampled_from([1, 2, 5])),
        step_minutes=draw(st.sampled_from([0.5, 1.0, 4.0])),
        speed_exponent=draw(st.sampled_from([0.0, 1.0])),
    )


@st.composite
def histories(draw: st.DrawFn, rule: HealthRule) -> History:
    """With stops, sensors that fail for a while or for good, and speeds and columns that are not always known."""
    records, sensors = draw(st.integers(12, 50)), draw(st.integers(1, 3))
    gaps = draw(arrays(np.float64, records, elements=st.sampled_from([1 / 6, 0.5, 1.0, 3.0, 9000.0])))
    steps = draw(arrays(np.float64, (records, sensors), elements=st.sampled_from([-0.2, -0.05, 0.0, 0.05, 0.3])))
    rms = 10 ** np.cumsum(steps, axis=0)
    rms[draw(arrays(np.bool_, (records, sensors), elements=st.just(value=True), fill=st.just(value=False)))] = np.nan
    values = st.sampled_from([-1.5, 0.0, 0.25, 2.0, np.nan])
    return History(
        "random/0",
        "",
        running_minutes(np.cumsum(gaps), rule),
        rms,
        draw(arrays(np.float32, (records, 2), elements=values)),
        ("a", "b"),
        draw(arrays(np.float64, records, elements=st.sampled_from([10.0, 20.0, 40.0, np.nan]))),
    )


ROW = RecordRow(
    trial="1",
    bearing="toy/1",
    condition="slow",
    index=0,
    minute=0.0,
    row=0,
    samples=1,
    columns=(0, 1),
    channels=("h", "v"),
    rate_hz=1000.0,
    unit="g",
    speed_hz=None,
    load_n=None,
    valid=True,
    reason=None,
    damaged=None,
    outer_race=None,
    inner_race=None,
    ball=None,
    cage=None,
    remaining_minutes=None,
    failed=None,
    sha256="0" * 64,
)


def life(bearing: str, records: int, *, failed: bool = True) -> list[RecordRow]:
    """One record a minute until the bearing is stopped."""
    row = replace(ROW, bearing=f"toy/{bearing}", trial=bearing, failed=failed)
    return [
        replace(row, index=k, row=k, minute=float(k), remaining_minutes=float(records - 1 - k)) for k in range(records)
    ]


def store_of(folder: Path, trials: Mapping[str, Sequence[RecordRow]]) -> Store:
    writer = StoreWriter("toy", folder)
    for name, rows in trials.items():
        writer.trial(name, np.zeros((max(row.row for row in rows) + 1, 1, 2), dtype=np.float32), rows)
    return writer.close()


def values_of(store: Store, values: Mapping[tuple[int, str], Mapping[str, float]]) -> pl.DataFrame:
    """A table of features with the values of each record and channel, the same for every bearing."""
    keys = store.table.select("bearing", "index", pl.col("channels").alias("channel")).explode("channel")
    rows = [
        {"bearing": bearing, "index": index, "channel": channel, **values[index, channel]}
        for bearing, index, channel in keys.iter_rows()
    ]
    return pl.DataFrame(rows)


ABSENT = """
import sys

class Absent:
    def find_spec(self, name, path=None, target=None):
        if name in ("torch", "polars", "sklearn"):
            raise ModuleNotFoundError(f"No module named '{name}'", name=name)

sys.meta_path.insert(0, Absent())
"""


def without_extras(code: str, *arguments: str) -> subprocess.CompletedProcess[str]:
    """Runs code in another process where what the extras bring cannot be imported, as in the service."""
    order = [sys.executable, "-c", ABSENT + code, *arguments]
    return subprocess.run(order, capture_output=True, text=True, check=False)
