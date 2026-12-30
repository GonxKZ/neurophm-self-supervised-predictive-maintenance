"""Which windows reach a training, how often and in which pairs.

Every window of these records says where it comes from: its four values are the number of its bearing, its record, its
channel and its position.
"""

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import Tensor, nn

from neurophm.config import UserError
from neurophm.contracts.arrays import Single
from neurophm.contracts.datasets import RecordRow
from neurophm.contracts.nn import Batch, Encoder, Pairing, Sampler, required
from neurophm.contracts.signals import Signal
from neurophm.datasets._store import Store, StoreWriter
from neurophm.signal.windows import windows
from neurophm.training.records import embed, record_sampler, split_names
from support import ROW
from training.toys import NothingIsRead

CHANNELS = ("h", "v")


@dataclass(frozen=True)
class Life:
    number: int  # what its windows say
    trial: str
    records: int
    channels: int = 2
    windows: int = 1
    every: float = 1.0  # minutes between records

    def matrix(self) -> Single:
        record, window, channel = np.indices((self.records, self.windows, self.channels))
        told = np.stack([np.full_like(record, self.number), record, channel, window], axis=2)
        return told.reshape(self.records, 4 * self.windows, self.channels).astype(np.float32)

    def rows(self, dataset: str) -> list[RecordRow]:
        row = replace(
            ROW,
            trial=self.trial,
            bearing=f"{dataset}/{self.trial}",
            samples=4 * self.windows,
            columns=tuple(range(self.channels)),
            channels=CHANNELS[: self.channels],
        )
        return [replace(row, index=k, row=k, minute=k * self.every) for k in range(self.records)]


def write(folder: Path, dataset: str, *lives: Life) -> Store:
    writer = StoreWriter(dataset, folder)
    for life in lives:
        writer.trial(life.trial, life.matrix(), life.rows(dataset))
    return writer.close()


def told(signal: Signal) -> Single:
    """The windows as they are. One that is negative stands for that of a broken sensor."""
    cut = signal.samples.reshape(len(signal.samples), -1, 4).copy()
    cut[(cut < 0).any(axis=2)] = np.nan
    return cut


def one(store: Store, *bearings: str) -> Sampler:
    names = [f"{store.dataset}/{name}" for name in bearings]
    return record_sampler([(store, 1.0)], names, "cpu", told)


def draw(sampler: Sampler, pairing: Pairing, size: int = 20_000, seed: int = 0) -> Batch:
    return sampler.batch(size, pairing, torch.Generator().manual_seed(seed))


def read(x: Tensor | None) -> Tensor:
    """[batch, 4] bearing, record, channel and window."""
    return required(x, "x")[:, 0].round().long()


def shares(values: Tensor) -> dict[int, float]:
    return {int(key): count / len(values) for key, count in Counter(values.numpy()).items()}


def distinct(values: Tensor) -> set[int]:
    return set(shares(values))


def test_each_dataset_gets_its_share_and_its_bearings_weigh_the_same(tmp_path: Path) -> None:
    """Also if one of them lasted a hundred times more, which is what happens between IMS and FEMTO."""
    long = write(tmp_path, "long", Life(1, "a", records=500), Life(2, "b", records=5), Life(9, "unseen", records=50))
    short = write(tmp_path, "short", Life(3, "a", records=20))
    sampler = record_sampler([(long, 0.6), (short, 0.2)], ["long/a", "long/b", "short/a"], "cpu", told)
    batch = draw(sampler, Pairing.NONE)
    assert batch.x.shape == (20_000, 1, 4)
    assert batch.y is None
    x = read(batch.x)
    assert shares(x[:, 0]) == pytest.approx({1: 0.375, 2: 0.375, 3: 0.25}, abs=0.02)
    assert batch.bearings == 3
    assert {(int(a), int(b)) for a, b in zip(x[:, 0], batch.bearing, strict=True)} == {(1, 0), (2, 1), (3, 2)}
    of_the_long_one = x[x[:, 0] == 1]
    assert len(distinct(of_the_long_one[:, 1])) == 500
    assert shares(of_the_long_one[:, 2]) == pytest.approx({0: 0.5, 1: 0.5}, abs=0.02)


def test_the_minute_is_the_running_time_of_the_record(tmp_path: Path) -> None:
    batch = draw(one(write(tmp_path, "toy", Life(1, "a", records=30, every=2.5)), "a"), Pairing.NONE, 100)
    torch.testing.assert_close(required(batch.minute, "minute"), 2.5 * read(batch.x)[:, 1].float())


@pytest.mark.parametrize(("channels", "count"), [(2, 1), (1, 3), (2, 4)])
def test_the_partner_is_another_window_or_channel_of_the_record(channels: int, count: int, tmp_path: Path) -> None:
    """With one window and two channels, as in FEMTO, it is always the other channel."""
    store = write(tmp_path, "toy", Life(1, "a", records=5, channels=channels, windows=count))
    batch = draw(one(store, "a"), Pairing.SAME_RECORD)
    x, y = read(batch.x), read(batch.y)
    assert torch.equal(x[:, :2], y[:, :2])
    places = [4 * z[:, 2] + z[:, 3] for z in (x, y)]
    assert (places[0] != places[1]).all()
    others = channels * count - 1
    found = shares(places[1][places[0] == 0])  # every other window is as likely
    assert found == pytest.approx(dict.fromkeys(found, 1 / others), abs=0.03)
    assert len(found) == others


def test_a_record_with_a_single_window_is_paired_with_the_next_one(tmp_path: Path) -> None:
    store = write(tmp_path, "toy", Life(1, "a", records=6, channels=1), Life(2, "b", records=3, channels=1))
    batch = draw(one(store, "a", "b"), Pairing.SAME_RECORD)
    x, y = read(batch.x), read(batch.y)
    assert torch.equal(x[:, 0], y[:, 0])
    last = torch.where(x[:, 0] == 1, 5, 2)
    assert torch.equal(
        y[:, 1], torch.where(x[:, 1] < last, x[:, 1] + 1, x[:, 1] - 1)
    )  # the last one has the one before


def test_the_rows_come_in_groups_of_one_bearing(tmp_path: Path) -> None:
    store = write(tmp_path, "toy", *(Life(k, str(k), records=40, windows=2) for k in range(1, 9)))
    batch = draw(one(store, *"12345678"), Pairing.SAME_BEARING, size=200)
    x, y = read(batch.x), read(batch.y)
    groups = [distinct(group) for group in torch.split(x[:, 0], 32)]
    assert all(len(group) == 1 for group in groups)
    assert len(set[int]().union(*groups)) > 2
    assert torch.equal(x[:, :2], y[:, :2])
    assert (x[:, 2:] != y[:, 2:]).any(1).all()
    assert len(distinct(x[:32, 1])) > 15  # and of many moments of its life


@pytest.mark.parametrize("every", [1 / 6, 1.0, 10.0], ids=["femto", "xjtu", "ims"])
def test_what_is_forecast_comes_later_in_the_same_sensor(every: float, tmp_path: Path) -> None:
    records = 400
    store = write(tmp_path, "toy", Life(1, "a", records=records, windows=3, every=every))
    batch = draw(one(store, "a"), Pairing.FUTURE)
    x, y = read(batch.x), read(batch.y)
    assert torch.equal(x[:, [0, 2]], y[:, [0, 2]])
    ahead = y[:, 1] - x[:, 1]
    assert (ahead >= 1).all()  # they never share a sample, because they never share a record
    minutes = ahead * every
    torch.testing.assert_close(required(batch.gap, "gap"), torch.log2(minutes))
    room = (records - 1 - x[:, 1]) * every
    assert (minutes <= 64).all()
    assert (minutes >= torch.minimum(room, torch.tensor(max(1.0, every))) - 1e-4).all()
    far = room >= 64
    octave = torch.log2(minutes[far]).floor().long()
    if every <= 1:  # the logarithm is uniform: each octave between 1 and 64 minutes comes out as often
        assert shares(octave) == pytest.approx(dict.fromkeys(range(6), 1 / 6), abs=0.03)
    else:  # with a record every ten minutes the next one stands for everything below twenty
        assert (ahead[far] == 1).float().mean().item() == pytest.approx(math.log2(20) / 6, abs=0.02)


def test_near_the_end_the_time_ahead_is_cut_to_what_the_bearing_lasted(tmp_path: Path) -> None:
    batch = draw(one(write(tmp_path, "toy", Life(1, "a", records=8, channels=1)), "a"), Pairing.FUTURE)
    x, y = read(batch.x), read(batch.y)
    assert distinct(x[:, 1]) == set(range(7))  # the last record has nothing after it
    # Seven minutes later there is a record too, but the time that is drawn is always less than what is left
    assert distinct(y[x[:, 1] == 0, 1]) == set(range(1, 7))
    assert distinct(y[x[:, 1] == 4, 1]) == {5, 6}
    assert distinct(y[x[:, 1] == 6, 1]) == {7}


def test_broken_sensors_and_records_that_are_not_valid_never_come_out(tmp_path: Path) -> None:
    life = Life(1, "a", records=12, windows=2)
    matrix, rows = life.matrix(), life.rows("toy")
    matrix[3, :, 1] = -1  # the vertical sensor stopped for a moment
    matrix[5, 4:, 0] = -1  # and the horizontal one half way through a record
    rows[8] = replace(rows[8], valid=False, reason="stopped")
    rows[9] = replace(rows[9], columns=(0,), channels=("h",))  # a sensor that is missing has no row at all
    writer = StoreWriter("toy", tmp_path)
    writer.trial("a", matrix, rows)
    sampler = one(writer.close(), "a")
    for pairing in Pairing:
        batch = draw(sampler, pairing, 5000)
        sides = [read(batch.x)] if batch.y is None else [read(batch.x), read(batch.y)]
        for side in sides:
            found = distinct(side[:, 1:] @ torch.tensor([100, 10, 1]))  # record, channel and window
            assert not found & {310, 311, 501, 800, 810, 910, 911}
            assert {300, 500, 511, 900} <= found
    batch = draw(sampler, Pairing.FUTURE, 5000)
    x, y = read(batch.x), read(batch.y)
    assert torch.equal(x[:, 2], y[:, 2])
    torch.testing.assert_close(required(batch.gap, "gap"), torch.log2((y[:, 1] - x[:, 1]).float()))


def test_the_numbers_that_reach_the_network_are_those_of_the_view(tmp_path: Path) -> None:
    """They are kept in 16 bits, each window with its own scale."""
    rng = np.random.default_rng(0)
    signals = (rng.normal(size=(6, 5120, 2)) * rng.uniform(0.01, 50, (6, 1, 2))).astype(np.float32)
    row = replace(ROW, trial="a", bearing="toy/a", samples=5120, rate_hz=25600.0)  # two windows
    rows = [replace(row, index=k, row=k, minute=float(k)) for k in range(6)]
    writer = StoreWriter("toy", tmp_path)
    writer.trial("a", signals, rows)
    store = writer.close()
    x = draw(record_sampler([(store, 1.0)], ["toy/a"], "cpu", windows), Pairing.NONE, 200).x[:, 0]
    cut = torch.cat([torch.from_numpy(windows(store.signal(k))).flatten(0, 1) for k in range(6)])
    error, _ = (x[:, None] - cut).abs().amax(2).min(1)
    assert (error < x.abs().amax(1) / 32767).all()
    assert len(distinct(torch.cdist(x, cut).argmin(1))) == 24


@pytest.mark.parametrize("pairing", Pairing)
def test_the_generator_decides_the_batch(pairing: Pairing, tmp_path: Path) -> None:
    sampler = one(write(tmp_path, "toy", Life(1, "a", records=50, windows=2)), "a")
    one_batch, same, other = (draw(sampler, pairing, 64, seed) for seed in (0, 0, 1))
    assert torch.equal(one_batch.x, same.x)
    assert not torch.equal(one_batch.x, other.x)
    if one_batch.y is not None:
        assert torch.equal(one_batch.y, required(same.y, "y"))


@pytest.mark.parametrize("pairing", Pairing)
def test_no_batch_reads_the_value_of_a_tensor(pairing: Pairing, tmp_path: Path) -> None:
    sampler = one(write(tmp_path, "toy", Life(1, "a", records=50, windows=2)), "a")
    with NothingIsRead():
        batch = sampler.batch(64, pairing, torch.Generator())
    assert batch.x.shape == (64, 1, 4)


def test_what_cannot_be_drawn_is_said_with_its_name(tmp_path: Path) -> None:
    store = write(tmp_path, "toy", Life(1, "a", records=9), Life(2, "b", records=1), Life(3, "c", 1, channels=1))
    with pytest.raises(UserError, match="toy has no bearing 'toy/z'"):
        one(store, "a", "z")
    with pytest.raises(UserError, match="other/a: not in any of the datasets, toy"):
        record_sampler([(store, 1.0)], ["toy/a", "other/a"], "cpu", told)
    with pytest.raises(UserError, match="none of the bearings is of toy"):
        record_sampler([(store, 1.0)], [], "cpu", told)
    assert draw(one(store, "a", "b"), Pairing.SAME_RECORD, 10).y is not None
    with pytest.raises(UserError, match="toy/b, toy/c: there is no record after another"):
        draw(one(store, "a", "b", "c"), Pairing.FUTURE)
    with pytest.raises(UserError, match="toy/c: there is a single window, so it cannot be paired"):
        draw(one(store, "a", "b", "c"), Pairing.SAME_RECORD)


def test_a_bearing_without_a_usable_window_is_an_error(tmp_path: Path) -> None:
    life = Life(1, "a", records=3)
    writer = StoreWriter("toy", tmp_path)
    writer.trial("a", -life.matrix() - 1, life.rows("toy"))
    with pytest.raises(UserError, match="toy/a: there is no window that can be used"):
        one(writer.close(), "a")


def test_the_store_is_left_as_it_was(tmp_path: Path) -> None:
    store = write(tmp_path, "toy", Life(1, "a", records=9))
    before = sorted(tmp_path.rglob("*"))
    draw(one(store, "a"), Pairing.NONE, 10)
    assert sorted(tmp_path.rglob("*")) == before


def test_a_split_can_name_a_bearing_or_its_trial(tmp_path: Path) -> None:
    rows = [replace(ROW, trial="3", bearing=f"ims/3-{k}", columns=(k - 1,), channels=("h",)) for k in (1, 2)]
    writer = StoreWriter("ims", tmp_path)
    writer.trial("3", np.ones((1, 1, 2), dtype=np.float32), rows)
    store = writer.close()
    assert split_names(store, ["ims/3-2"]) == ["ims/3", "ims/3-2"]
    assert split_names(store, ["ims/3-1", "ims/3-2"]) == ["ims/3", "ims/3-1", "ims/3-2"]


class Repeats(Encoder):
    """Its vector is the window itself."""

    def __init__(self) -> None:
        super().__init__()
        self.inputs, self.length, self.width = 1, 4, 4
        self.gain = nn.Parameter(torch.ones(4))

    def forward(self, x: Tensor) -> Tensor:
        assert len(x), "some networks do not admit an empty batch"
        return x[:, 0] * self.gain


def test_the_vector_of_a_channel_is_the_mean_of_its_windows(tmp_path: Path) -> None:
    life = Life(7, "a", records=300, windows=3)
    matrix = life.matrix()
    matrix[2, :, 1] = -1
    matrix[4, 8:, 0] = -1  # its last window
    writer = StoreWriter("toy", tmp_path)
    writer.trial("a", matrix, life.rows("toy"))
    store = writer.close()
    rows: Sequence[int] = [5, 2, 4, *range(100, 300)]
    vectors = embed(Repeats(), store, rows, told)
    assert len(vectors) == len(rows)
    assert all(v.dtype == np.float32 for v in vectors)
    np.testing.assert_array_equal(vectors[0], [[7, 5, 0, 1], [7, 5, 1, 1]])
    np.testing.assert_array_equal(vectors[1], [[7, 2, 0, 1], [np.nan] * 4])
    np.testing.assert_array_equal(vectors[2], [[7, 4, 0, 0.5], [7, 4, 1, 1]])
    np.testing.assert_array_equal(vectors[-1], [[7, 299, 0, 1], [7, 299, 1, 1]])
    assert embed(Repeats(), store, [], told) == []


def test_a_record_without_a_usable_window_has_no_vector(tmp_path: Path) -> None:
    life = Life(7, "a", records=1)
    writer = StoreWriter("toy", tmp_path)
    writer.trial("a", -life.matrix() - 1, life.rows("toy"))
    (vector,) = embed(Repeats(), writer.close(), [0], told)
    np.testing.assert_array_equal(vector, np.full((2, 4), np.nan))
