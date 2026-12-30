"""The converted files of a dataset, written and read back."""

from dataclasses import asdict, fields, replace
from pathlib import Path
from typing import BinaryIO

import numpy as np
import polars as pl
import pytest

import support
from neurophm.config import UserError
from neurophm.contracts.datasets import RecordRow, RecordSink
from neurophm.datasets._store import Store, StoreWriter, pending

ROW = replace(support.ROW, bearing="toy/1-1", samples=4, columns=(0,), channels=("x",), speed_hz=30.0)


def shared_trial() -> tuple[np.ndarray, list[RecordRow]]:
    """Two records with the sensors of two bearings: columns 0 and 2 belong to the first one and 1 to the second."""
    samples = np.arange(24, dtype=np.int16).reshape(2, 4, 3)
    first = [replace(ROW, index=k, minute=10.0 * k, row=k, columns=(2, 0), channels=("x", "y")) for k in (0, 1)]
    second = [replace(ROW, bearing="toy/1-2", index=k, minute=10.0 * k, row=k, columns=(1,)) for k in (0, 1)]
    return samples, first + second


def written(folder: Path) -> Store:
    writer = StoreWriter("toy", folder)
    samples, rows = shared_trial()
    writer.trial("1", samples, rows, scale=0.5)
    # The second record is shorter, and its zeros are not part of it
    alone = np.array([[[1.5], [2.5], [3.5], [4.5]], [[5.5], [6.5], [0.0], [0.0]]], dtype=np.float32)
    row = replace(ROW, trial="2_1", bearing="toy/2_1", condition="fast", load_n=4000.0, unit="V")
    writer.trial("2_1", alone, [row, replace(row, index=3, minute=1.0, row=1, samples=2)])
    return writer.close()


def test_each_bearing_gets_its_own_columns_in_physical_units(tmp_path: Path) -> None:
    store = written(tmp_path)
    assert store.table["bearing"].to_list() == ["toy/1-1", "toy/1-1", "toy/1-2", "toy/1-2", "toy/2_1", "toy/2_1"]
    signal = store.signal(1)  # the second record of the first bearing: samples 12 to 23
    np.testing.assert_array_equal(signal.samples, [[7.0, 8.5, 10.0, 11.5], [6.0, 7.5, 9.0, 10.5]])
    assert signal.samples.dtype == np.float32
    assert (signal.channels, signal.rate_hz, signal.unit) == (("x", "y"), 1000.0, "g")
    assert (signal.speed_hz, signal.load_n) == (30.0, None)
    np.testing.assert_array_equal(store.signal(2).samples, [[0.5, 2.0, 3.5, 5.0]])


def test_a_short_record_comes_without_its_padding(tmp_path: Path) -> None:
    signal = written(tmp_path).signal(5)
    np.testing.assert_array_equal(signal.samples, [[5.5, 6.5]])
    assert (signal.unit, signal.load_n) == ("V", 4000.0)


def test_the_table_has_one_column_for_each_field_of_a_record(tmp_path: Path) -> None:
    table = written(tmp_path).table
    assert table.columns == [field.name for field in fields(RecordRow)]
    last = replace(ROW, trial="2_1", bearing="toy/2_1", condition="fast", load_n=4000.0, unit="V")
    last = replace(last, index=3, minute=1.0, row=1, samples=2)
    assert table.row(5, named=True) == {**asdict(last), "columns": [0], "channels": ["x"]}


def test_a_trial_stands_for_all_its_bearings(tmp_path: Path) -> None:
    store = written(tmp_path)
    assert store.bearings(["toy/2_1", "toy/1"]) == ["toy/2_1", "toy/1-1", "toy/1-2"]
    assert store.bearings(["toy/1-2", "toy/1", "toy/1-2"]) == ["toy/1-2", "toy/1-1"]
    with pytest.raises(UserError, match="toy has no bearing 'toy/9'"):
        store.bearings(["toy/1", "toy/9"])


def test_missing_data_say_where_they_were_looked_for(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEUROPHM_DATA", str(tmp_path / "elsewhere"))
    with pytest.raises(UserError, match=r"no converted files of 'toy' in .*/elsewhere/toy.*NEUROPHM_DATA.*convert"):
        Store("toy")


@pytest.mark.parametrize("name", ["records.parquet", "signals/2_1.npy"])
def test_a_file_that_somebody_deleted_is_named(tmp_path: Path, name: str) -> None:
    written(tmp_path)
    (tmp_path / "toy" / name).unlink()
    with pytest.raises(UserError, match=rf"/toy/{name} does not exist"):
        Store("toy", tmp_path).signal(5)


class Payload:
    """An object that creates a file when pickle reads it."""

    def __init__(self, mark: Path) -> None:
        self.mark = mark

    def __reduce__(self) -> tuple[object, ...]:
        return Path.touch, (self.mark,)


def test_a_matrix_that_carries_code_does_not_run_it(tmp_path: Path) -> None:
    written(tmp_path)
    np.save(tmp_path / "toy" / "signals" / "2_1.npy", np.array([Payload(tmp_path / "it-ran")]), allow_pickle=True)
    with pytest.raises(ValueError, match="Python objects"):
        Store("toy", tmp_path).signal(5)
    assert not (tmp_path / "it-ran").exists()


def test_a_conversion_that_stops_half_way_cannot_be_read(tmp_path: Path) -> None:
    written(tmp_path)
    writer = StoreWriter("toy", tmp_path)  # the files of before are no longer a whole
    writer.trial("1", *shared_trial())
    with pytest.raises(UserError, match="no converted files"):
        Store("toy", tmp_path)


def test_a_table_that_somebody_changed_is_rejected(tmp_path: Path) -> None:
    store = written(tmp_path)
    store.table.with_columns(speed_hz=pl.lit(1.0)).write_parquet(tmp_path / "toy" / "records.parquet")
    with pytest.raises(UserError, match=r"records.parquet has changed since it was converted"):
        Store("toy", tmp_path)


def test_the_fingerprint_depends_on_the_data_and_not_on_the_order_of_writing(tmp_path: Path) -> None:
    samples, rows = shared_trial()
    other = [replace(ROW, trial="2", bearing="toy/2", row=0)]
    prints: list[str] = []
    for name, order, gain in (("a", (0, 1), 1), ("b", (1, 0), 1), ("c", (0, 1), 2)):
        writer = StoreWriter("toy", tmp_path / name)
        for k in order:
            if k == 0:
                writer.trial("1", samples, rows)
            else:
                writer.trial("2", samples[:1] * gain, other)
        prints.append(writer.close().sha256)
    assert prints[0] == prints[1] != prints[2]


def test_the_writer_is_what_the_datasets_expect(tmp_path: Path) -> None:
    assert isinstance(StoreWriter("toy", tmp_path), RecordSink)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"trial": "2"}, "belongs to trial 2"),
        ({"bearing": "other/1-1"}, "other/1-1 is not a bearing of toy"),
        ({"index": 0}, "record 0 is repeated"),
        ({"minute": 0.0}, "minutes do not grow"),
        ({"row": 2}, "row 2 is not in the matrix"),
        ({"samples": 5}, "5 samples"),
        ({"samples": 0}, "0 samples"),
        ({"columns": (3,)}, "columns .3,. is not in the matrix"),
        ({"columns": (0, 1)}, "2 columns for 1 channels"),
        ({"minute": float("nan")}, "record 1 has no minute"),
        ({"minute": float("inf")}, "record 1 has no minute"),
    ],
)
def test_a_row_that_contradicts_its_matrix_is_rejected(
    tmp_path: Path, changes: dict[str, object], message: str
) -> None:
    samples, _ = shared_trial()
    second = replace(ROW, index=1, minute=1.0, row=1)
    writer = StoreWriter("toy", tmp_path)
    with pytest.raises(ValueError, match=message):
        writer.trial("1", samples, [ROW, replace(second, **changes)])
    assert not (tmp_path / "toy" / "signals" / "1.npy").exists()


def test_a_bearing_with_one_record_also_needs_its_minute(tmp_path: Path) -> None:
    samples, _ = shared_trial()
    with pytest.raises(ValueError, match=r"toy/1-1: record 0 has no minute"):
        StoreWriter("toy", tmp_path).trial("1", samples, [replace(ROW, minute=float("nan"))])


def two_trials(folder: Path, made_from: str | None, *, cut: bool = False) -> tuple[list[str], str | None]:
    """The trials that had to be written, and the fingerprint of the store unless the conversion is cut."""
    writer = StoreWriter("toy", folder, made_from)
    samples, rows = shared_trial()
    trials = {"1": rows, "2": [replace(ROW, trial="2", bearing="toy/2")]}
    written: list[str] = []
    for name, records in trials.items():
        if pending(writer, name):
            writer.trial(name, samples, records, scale=0.1 + 0.2)
            written.append(name)
        if cut:
            return written, None
    return written, writer.close().sha256


def test_a_conversion_that_is_cut_goes_on_and_gives_the_same(tmp_path: Path) -> None:
    whole = two_trials(tmp_path / "whole", "these files")
    assert two_trials(tmp_path / "cut", "these files", cut=True) == (["1"], None)
    assert two_trials(tmp_path / "cut", "these files") == (["2"], whole[1])
    assert two_trials(tmp_path / "cut", "these files") == ([], whole[1])
    np.testing.assert_array_equal(
        Store("toy", tmp_path / "cut").signal(0).samples, Store("toy", tmp_path / "whole").signal(0).samples
    )


def test_a_trial_is_only_kept_if_it_comes_from_the_same_and_nobody_changed_it(tmp_path: Path) -> None:
    whole = two_trials(tmp_path, "these files")
    assert two_trials(tmp_path, "other files")[0] == ["1", "2"]
    assert two_trials(tmp_path, None)[0] == ["1", "2"], "whoever does not say where they come from writes them again"
    assert two_trials(tmp_path, "these files")[0] == ["1", "2"], "and nothing is left of what they came from before"
    matrix = tmp_path / "toy" / "signals" / "2.npy"
    content = matrix.read_bytes()
    matrix.write_bytes(content[:-1] + bytes([content[-1] ^ 1]))
    assert two_trials(tmp_path, "these files") == (["2"], whole[1])


def test_the_store_can_be_read_until_something_changes(tmp_path: Path) -> None:
    two_trials(tmp_path, "these files")
    writer = StoreWriter("toy", tmp_path, "these files")
    assert writer.has("1")
    assert len(Store("toy", tmp_path).table) == 5


def test_a_cut_while_a_trial_is_written_leaves_the_one_before(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def cut(output: BinaryIO, samples: np.ndarray) -> None:
        output.write(samples.tobytes()[:7])
        raise KeyboardInterrupt

    writer = StoreWriter("toy", tmp_path, "these files")
    samples, rows = shared_trial()
    writer.trial("1", samples, rows)
    monkeypatch.setattr(np, "save", cut)
    with pytest.raises(KeyboardInterrupt):
        writer.trial("2", samples, [replace(ROW, trial="2", bearing="toy/2")])
    assert sorted(path.name for path in (tmp_path / "toy" / "signals").iterdir()) == ["1.npy", "1.parquet"]
    with pytest.raises(UserError, match="no converted files"):
        Store("toy", tmp_path)


def test_the_name_of_a_trial_cannot_leave_the_folder(tmp_path: Path) -> None:
    samples, _ = shared_trial()
    with pytest.raises(ValueError, match="invalid trial name"):
        StoreWriter("toy", tmp_path).trial("../1", samples, [replace(ROW, trial="../1")])


def test_a_trial_is_written_once(tmp_path: Path) -> None:
    writer = StoreWriter("toy", tmp_path)
    writer.trial("1", *shared_trial())
    with pytest.raises(ValueError, match="trial 1 was already written"):
        writer.trial("1", *shared_trial())


def test_a_bearing_belongs_to_one_trial(tmp_path: Path) -> None:
    samples, rows = shared_trial()
    writer = StoreWriter("toy", tmp_path)
    writer.trial("1", samples, rows)
    with pytest.raises(ValueError, match="already in another trial"):
        writer.trial("2", samples, [replace(ROW, trial="2")])
