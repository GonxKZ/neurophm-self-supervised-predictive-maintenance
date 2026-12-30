"""`neurophm features`: the same table with any number of processes, and also after a cut."""

import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from neurophm.cli import main
from neurophm.commands import features
from neurophm.contracts.datasets import RecordRow
from neurophm.datasets._features import read_features
from neurophm.datasets._store import Matrix, Store, StoreWriter
from neurophm.datasets.synthetic import Params, Synthetic
from neurophm.signal import definition
from neurophm.signal.indicators import indicators

ORDER = ["features", "synthetic", "--processes", "1"]


class LosesASensor(StoreWriter):
    """In the fourth record of each bearing, the second sensor gives the same number all the time."""

    def trial(self, name: str, samples: Matrix, rows: Sequence[RecordRow], scale: float = 1.0) -> None:
        samples = samples.copy()
        samples[3, :, 1] = 0.5
        super().trial(name, samples, rows, scale)


def convert(data: Path, writer: StoreWriter, records: int = 20) -> None:
    """A bearing with a record each minute. Every sixteen are a part."""
    Synthetic(Params(bearings=1, least_minutes=records, most_minutes=records, seconds=0.1)).convert(data, writer)
    writer.close()


@pytest.fixture(scope="module")
def computed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The converted files and their table."""
    data = tmp_path_factory.mktemp("data")
    convert(data, LosesASensor("synthetic", data))
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("NEUROPHM_DATA", str(data))
        assert main(ORDER) == 0
    return data


@pytest.fixture
def data(computed: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The same files in a folder of its own."""
    folder = tmp_path / "data"
    shutil.copytree(computed, folder)
    monkeypatch.setenv("NEUROPHM_DATA", str(folder))
    return folder


def table(data: Path) -> Path:
    return data / "synthetic" / "features" / "indicators.parquet"


def parts(data: Path) -> list[str]:
    return sorted(path.name for path in table(data).with_name("indicators.parts").glob("*"))


def test_there_is_a_row_for_each_record_and_channel(computed: Path) -> None:
    store = Store("synthetic", computed)
    found = read_features(store, "indicators")
    assert len(found.table) == 40
    assert parts(computed) == []
    expected = indicators(store.signal(17), store.geometry("synthetic/1"), entropy=True)
    rows = found.table.filter(pl.col("index") == 17)
    assert rows["channel"].to_list() == ["horizontal", "vertical"]
    np.testing.assert_array_equal(rows.select(expected.names).to_numpy(), expected.values)
    assert found.names == expected.names[1:]


def test_four_processes_write_the_same_file_as_one(
    computed: Path, data: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    table(data).unlink()
    assert main([*ORDER[:-1], "4"]) == 0
    assert table(data).read_bytes() == table(computed).read_bytes()
    out = capsys.readouterr().out
    assert "20 records, 0 of 2 parts already computed" in out
    assert f"{table(data)}: 40 rows" in out
    assert "1 records with the warning 'flat_channel'" in out


def test_after_a_cut_it_goes_on_from_there(
    computed: Path, data: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    table(data).unlink()
    compute, starts = features.compute_part, list[int]()

    def once(dataset: str, folder: Path, first: int) -> None:
        if starts:
            raise KeyboardInterrupt
        starts.append(first)
        compute(dataset, folder, first)

    monkeypatch.setattr(features, "compute_part", once)
    assert main(ORDER) == 130
    assert parts(data) == ["000000.parquet"]
    assert not table(data).exists()

    starts.clear()
    assert main(ORDER) == 0
    assert starts == [16]
    assert "1 of 2 parts already computed" in capsys.readouterr().out
    assert table(data).read_bytes() == table(computed).read_bytes()


@pytest.mark.parametrize("seconds", [0.0, 0.1, 0.3])
def test_ctrl_c_with_several_processes_leaves_whole_parts(
    seconds: float, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A terminal sends it to every process of the order at once, and here the others are still starting."""
    convert(tmp_path, StoreWriter("synthetic", tmp_path), records=160)
    monkeypatch.setenv("NEUROPHM_DATA", str(tmp_path))
    order = [sys.executable, "-m", "neurophm.cli", *ORDER[:-1], "2"]
    with subprocess.Popen(order, stderr=subprocess.PIPE, text=True, start_new_session=True) as running:
        children = Path(f"/proc/{running.pid}/task/{running.pid}/children")
        while len(children.read_text(encoding="utf-8").split()) < 2:  # the first one is a guard that Python starts
            assert running.poll() is None
            time.sleep(0.005)
        time.sleep(seconds)
        os.killpg(running.pid, signal.SIGINT)
        _, errors = running.communicate(timeout=300)  # until the last one that can write there has ended
    assert errors == "neurophm: interrupted\n"
    assert running.returncode == 130
    assert set(parts(tmp_path)) < {f"{first:06d}.parquet" for first in range(0, 160, 16)}


@pytest.mark.parametrize("changed", ["the definition", "the files"])
def test_records_of_another_definition_or_from_other_files_are_not_mixed(
    changed: str, data: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    features.compute_part("synthetic", data, 16)
    if changed == "the definition":
        monkeypatch.setattr(definition, "HAMPEL", definition.Hampel(threshold=4.0))
    else:
        convert(data, StoreWriter("synthetic", data))
    assert main(ORDER) == 1
    message = capsys.readouterr().err
    assert "000016.parquet was computed with another definition of the signal, or from other files" in message
    assert f"delete {table(data).with_name('indicators.parts')} to start again" in message
    assert parts(data) == ["000016.parquet"]


def test_a_table_is_only_computed_again_if_it_is_of_no_use(
    data: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def stop(dataset: str, folder: Path, first: int) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(features, "compute_part", stop)
    assert main(ORDER) == 0
    assert "already has the 40 rows of synthetic" in capsys.readouterr().out
    monkeypatch.setattr(definition, "HAMPEL", definition.Hampel(threshold=4.0))
    assert main(ORDER) == 130
    assert "0 of 2 parts already computed" in capsys.readouterr().out


def test_a_dataset_that_is_not_there_is_an_error(data: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["features", "nothing"]) == 1
    assert "there are no converted files of 'nothing'" in capsys.readouterr().err


@pytest.mark.parametrize("processes", ["0", "-1", "many"])
def test_a_wrong_number_of_processes_is_rejected(processes: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stopped:
        main([*ORDER[:-1], processes])
    assert stopped.value.code == 2
    assert "--processes" in capsys.readouterr().err
