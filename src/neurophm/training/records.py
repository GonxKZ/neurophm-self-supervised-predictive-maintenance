"""Batches of windows straight from the converted records, and the vector that an encoder gives to each of them.

The windows are prepared once and kept in 16 bits, each one with its own scale. With a GPU they live in its memory, and
without one they are read from the disk. A batch is the same calculation with indices in both cases.
"""

import tempfile
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from itertools import batched
from typing import NamedTuple

import numpy as np
import polars as pl
import torch
from torch import Tensor

from neurophm.config import UserError
from neurophm.contracts.arrays import Double, Flags, Index, Single
from neurophm.contracts.nn import Batch, Encoder, Pairing, Sampler
from neurophm.contracts.signals import Signal
from neurophm.datasets._store import Store

type View = Callable[[Signal], Single]  # [channels, windows, length]: `windows` or `order_spectrum`

_GROUP = 32  # rows of one bearing drawn together when its negatives have to come from it
_LONGEST = 64.0  # minutes from a window to the one that is forecast from it
_PEAK = 32767  # of an integer of 16 bits
_THREADS = 4  # that prepare records: NumPy and SciPy leave the interpreter free while they work
_AHEAD = 64  # records that they prepare before anybody asks for them
_TOGETHER = 512  # windows that go through an encoder at once


class _Part(NamedTuple):
    """What one sensor measured in one record, if any of its windows can be used."""

    bearing: int
    sensor: int
    minute: float
    first: int  # its windows: where they start and how many they are
    size: int
    record: int  # and those of the whole record, with the ones of its other sensors
    total: int


class _RecordSampler:
    """Draws a dataset by its share, one of its bearings and, among all that was recorded of it, a window."""

    def __init__(
        self,
        pool: Tensor,
        scale: Tensor,
        parts: Iterable[_Part],
        names: Sequence[str],
        shares: Sequence[tuple[float, int]],
    ) -> None:
        """`shares` has the weight of each dataset and how many bearings it brings. `names` has them in that order."""
        device = pool.device

        def put(values: Index | Double) -> Tensor:
            return torch.from_numpy(np.ascontiguousarray(values)).to(device)

        def by_bearing(places: Index) -> tuple[Tensor, Tensor, Tensor]:
            """Some of the parts and, for each bearing, where its own start among them and how many they are."""
            first, end = (np.searchsorted(bearing[places], np.arange(len(names)), side) for side in ("left", "right"))
            return put(places), put(first), put(end - first)

        lines = sorted(parts)  # by bearing, by sensor and by time
        bearing, sensor, minute, first, count, record, total = map(np.array, zip(*lines, strict=True))
        place = np.arange(len(lines))
        starts = np.flatnonzero(np.diff(bearing, prepend=-1) | np.diff(sensor, prepend=-1))  # of each sensor
        track = np.searchsorted(starts, place, side="right") - 1
        end = np.append(starts[1:], len(lines))[track] - 1
        followed = place < end  # there is another record of that sensor after this one

        self._pool, self._scale, self._bearings = pool, scale, len(names)
        self._final = _listed(names, set(range(len(names))) - set(bearing[followed].tolist()))
        self._single = _listed(names, set(bearing[(total == 1) & ~followed & (place == starts[track])].tolist()))
        weights = np.cumsum([weight for weight, _ in shares])
        counts = np.array([count for _, count in shares])
        self._limits, self._brings = put(weights[:-1] / weights[-1]), (put(np.cumsum(counts) - counts), put(counts))
        self._all, self._followed = by_bearing(place), by_bearing(np.flatnonzero(followed))
        self._minute, self._end = put(minute), put(end)
        self._first, self._count, self._record, self._total = map(put, (first, count, record, total))
        self._beside = put(np.where(followed, place + 1, np.maximum(place - 1, 0)))
        # The sensors one after another in a single line of time, so that one search finds a moment in any of them
        self._when = put(track * (np.ptp(minute) + 2 * _LONGEST) + minute)

    def batch(self, size: int, pairing: Pairing, generator: torch.Generator) -> Batch:
        draw = torch.rand(6, size, device=self._pool.device, generator=generator).double()
        dataset = torch.searchsorted(self._limits, draw[0], right=True)
        first, count = self._brings
        bearing = _pick(draw[1], first[dataset], count[dataset])
        if pairing is Pairing.SAME_BEARING:
            bearing = bearing[torch.arange(size, device=bearing.device) // _GROUP]
        if pairing is Pairing.FUTURE and self._final:
            raise UserError(f"{self._final}: there is no record after another, so nothing can be forecast")
        places, first, count = self._followed if pairing is Pairing.FUTURE else self._all
        at = places[_pick(draw[2], first[bearing], count[bearing])]
        window = _pick(draw[3], self._first[at], self._count[at])
        minute, y, gap = self._minute[at], None, None
        if pairing is Pairing.FUTURE:
            later = self._later(at, draw[4])
            y = self._windows(_pick(draw[5], self._first[later], self._count[later]))
            gap = torch.log2(self._minute[later] - minute).float()
        elif pairing is not Pairing.NONE:
            y = self._windows(self._partner(at, window, draw[4], draw[5]))
        return Batch(self._windows(window), bearing, self._bearings, y=y, gap=gap, minute=minute.float())

    def _windows(self, index: Tensor) -> Tensor:
        """[batch, 1, length]"""
        return (self._pool.index_select(0, index) * self._scale.index_select(0, index)[:, None])[:, None]

    def _partner(self, at: Tensor, window: Tensor, one: Tensor, other: Tensor) -> Tensor:
        """Another window of the record or, if it only has that one, a window of the record beside it."""
        if self._single:
            raise UserError(f"{self._single}: there is a single window, so it cannot be paired with another")
        first, total, beside = self._record[at], self._total[at], self._beside[at]
        turn = _pick(one, torch.ones_like(total), (total - 1).clamp(min=1))
        elsewhere = _pick(other, self._first[beside], self._count[beside])
        return torch.where(total > 1, first + (window - first + turn) % total, elsewhere)

    def _later(self, at: Tensor, draw: Tensor) -> Tensor:
        """The last record within a time from one minute to `_LONGEST`, or to the end, with a uniform logarithm.

        It is at least the next record, also where they are further apart than that time.
        """
        room = (self._minute[self._end[at]] - self._minute[at]).clamp(1, _LONGEST)
        until = self._when[at] + room**draw + 1e-6
        return torch.maximum(torch.searchsorted(self._when, until, right=True) - 1, at + 1)


def _pick(draw: Tensor, first: Tensor, count: Tensor) -> Tensor:
    """One of the `count` positions from `first`. `draw` is always less than one."""
    return first + (draw * count).long()


def _listed(names: Sequence[str], chosen: Iterable[int]) -> str:
    return ", ".join(names[k] for k in sorted(chosen))


def record_sampler(stores: Sequence[tuple[Store, float]], bearings: Sequence[str], device: str, view: View) -> Sampler:
    """Every bearing weighs the same inside its dataset, and each dataset gets the share it comes with.

    Only the proportion between the shares counts. Records that are not valid and windows of a flat channel are left
    out.
    """
    groups = _by_store([store for store, _ in stores], bearings)
    names = [name for group in groups for name in group]
    number = {name: k for k, name in enumerate(names)}
    sensors: dict[str, int] = {}
    parts: list[_Part] = []
    scales: list[Single] = []
    written = 0
    # The windows go to a file without a name, next to the data because the temporary folder may be in memory
    with tempfile.TemporaryFile(dir=stores[0][0].folder) as file:
        for (store, _), group in zip(stores, groups, strict=True):
            chosen = pl.col("valid") & pl.col("bearing").is_in(group)
            table = store.table.with_row_index("at").filter(chosen).select("at", "bearing", "minute", "channels")
            prepared = _prepared(store, table["at"].to_list(), view)
            for (_, name, minute, channels), (known, kept) in zip(table.iter_rows(), prepared, strict=True):
                scale = (np.abs(kept).max(axis=1, initial=0) / _PEAK).astype(np.float32)
                file.write(np.rint(kept / np.where(scale > 0, scale, 1)[:, None]).astype(np.int16).tobytes())
                scales.append(scale)
                record, total = written, len(kept)
                for channel, count in zip(channels, known.sum(axis=1).tolist(), strict=True):
                    if count:
                        sensor = sensors.setdefault(channel, len(sensors))
                        parts.append(_Part(number[name], sensor, minute, written, count, record, total))
                    written += count
        silent = set(range(len(names))) - {part.bearing for part in parts}
        if silent:
            raise UserError(f"{_listed(names, silent)}: there is no window that can be used")
        length = file.tell() // np.dtype(np.int16).itemsize // written
        file.flush()
        stored = torch.from_numpy(np.memmap(file, dtype=np.int16, mode="r+", shape=(written, length)))
        pool = stored.to(device)  # without a GPU it is still the file
    shares = [(share, len(group)) for (_, share), group in zip(stores, groups, strict=True)]
    return _RecordSampler(pool, torch.from_numpy(np.concatenate(scales)).to(device), parts, names, shares)


def _by_store(stores: Sequence[Store], bearings: Sequence[str]) -> list[list[str]]:
    """The bearings of each dataset. All of them have to be in one, and every dataset has to bring some."""
    groups: list[list[str]] = []
    left = dict.fromkeys(bearings)
    for store in stores:
        own = [name for name in left if name.startswith(f"{store.dataset}/")]
        if not own:
            raise UserError(f"none of the bearings is of {store.dataset}")
        groups.append(store.bearings(own))
        for name in own:
            del left[name]
    if left:
        raise UserError(f"{', '.join(left)}: not in any of the datasets, {', '.join(s.dataset for s in stores)}")
    return groups


def _prepared(store: Store, rows: Iterable[int], view: View) -> Iterator[tuple[Flags, Single]]:
    """For each record, which of its windows can be used, as [channels, windows], and those windows."""

    def prepare(row: int) -> tuple[Flags, Single]:
        cut = view(store.signal(row))
        known = np.isfinite(cut).all(axis=2)
        return known, cut[known]

    with ThreadPoolExecutor(_THREADS) as threads:
        for some in batched(rows, _AHEAD):
            yield from threads.map(prepare, some)


def split_names(store: Store, bearings: Sequence[str]) -> list[str]:
    """Every name that a split may give to those bearings: their own and those of their trials, such as "ims/3"."""
    trials = store.table.filter(pl.col("bearing").is_in(bearings))["trial"].unique().to_list()
    return sorted({*bearings, *(f"{store.dataset}/{trial}" for trial in trials)})


@torch.no_grad()
def embed(encoder: Encoder, store: Store, rows: Sequence[int], view: View) -> list[Single]:
    """For each row, [channels, width]: the mean over the windows of each channel, on the device of the encoder.

    A window that cannot be used does not count, and the vector of a channel without any other is NaN.
    """
    device = next(encoder.parameters()).device
    vectors: list[Single] = []
    for some in batched(_prepared(store, rows, view), _AHEAD):
        windows = np.concatenate([kept for _, kept in some])
        coded = np.empty((len(windows), encoder.width), dtype=np.float32)
        for at in range(0, len(windows), _TOGETHER):
            x = torch.from_numpy(windows[at : at + _TOGETHER])[:, None]
            coded[at : at + _TOGETHER] = encoder(x.to(device)).float().cpu().numpy()
        start = 0
        for known, _ in some:
            own = np.full((len(known), encoder.width), np.nan, dtype=np.float32)
            for channel, count in enumerate(known.sum(axis=1).tolist()):  # the windows come channel by channel
                if count:
                    own[channel] = coded[start : start + count].mean(axis=0)
                    start += count
            vectors.append(own)
    return vectors
