"""The program that measures the steps, without a GPU and with networks that take nothing."""

import json
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch

from neurophm.components import available
from neurophm.config import Choice
from neurophm.contracts.nn import Batch, Pairing, Sampler, required
from neurophm.contracts.runs import ExperimentFile
from neurophm.runs import Run, open_run
from neurophm.training import benchmark
from neurophm.training.benchmark import Case, all_cases, make_samplers

PATCH = {"record": 256, "trend": 4}


@pytest.fixture(autouse=True)
def _place(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "runs").mkdir()
    threads = torch.get_num_threads()
    yield
    torch.set_num_threads(threads)


def a_run() -> Run:
    file = ExperimentFile(experiment=Choice(name="training_benchmark"), seeds=(0,))
    return open_run(file, ("python", "-m", "neurophm.training.benchmark"))


def lines(run: Run) -> dict[str, dict[str, Any]]:
    entries = map(json.loads, (run.directory / "metrics.jsonl").read_text().splitlines())
    return {entry["unit"]: entry for entry in entries}


def small(level: str, name: str) -> Case:
    (case,) = (case for case in all_cases() if (case.level, case.name, case.batch) == (level, name, 256))
    network = Choice(name="patch_transformer", params={"patch": PATCH[level], "width": 16, "depth": 1})
    return replace(case, network=network, batch=16)


def test_every_objective_has_a_case_at_both_levels() -> None:
    units = [case.unit for case in all_cases()]
    assert len(set(units)) == len(units)
    for level in ("record", "trend"):
        assert {f"{level}/{name}/256" for name in available("objectives")} <= set(units)
        assert {f"{level}/supervised/64", f"{level}/latent_forecast/slow_copy/256"} <= set(units)


@pytest.fixture(scope="module")
def samplers(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Sampler]:
    return make_samplers(2, tmp_path_factory.mktemp("data"), "cpu")


@pytest.mark.parametrize("pairing", Pairing)
def test_the_samplers_give_what_every_objective_asks_for(pairing: Pairing, samplers: dict[str, Sampler]) -> None:
    for level, shape in (("record", (256, 1, 2560)), ("trend", (256, 69, 16))):
        batch = samplers[level].batch(256, pairing, torch.Generator().manual_seed(0))
        assert batch.x.shape == shape
        assert set(required(batch.target, "target").numpy()) == {0, 1}
        if pairing is not Pairing.NONE:
            assert required(batch.y, "y").shape == shape
        if pairing is Pairing.FUTURE:
            assert 0 <= required(batch.gap, "gap").min() <= required(batch.gap, "gap").max() <= 6
        if pairing is Pairing.SAME_BEARING:
            assert all((group == group[0]).all() for group in torch.split(batch.bearing, 32))


def test_the_rows_of_a_trend_never_share_a_minute_with_the_ones_that_follow() -> None:
    trends = benchmark.Trends("cpu")
    minutes = trends.rows.shape[1]
    trends.rows = torch.arange(minutes)[None, :, None].expand_as(trends.rows).float()
    batch = trends.batch(1000, Pairing.FUTURE, torch.Generator().manual_seed(0))
    now, later = batch.x[:, 0], required(batch.y, "y")[:, 0]
    torch.testing.assert_close(now, now[:, :1] + torch.arange(16))
    torch.testing.assert_close((later[:, 0] - now[:, -1]).log2(), required(batch.gap, "gap"))
    assert (later[:, 0] > now[:, -1]).all()


def test_a_case_says_what_it_cost_and_that_it_repeats(samplers: dict[str, Sampler]) -> None:
    cases = [small("record", "autoencoder"), small("trend", "latent_forecast/slow_copy")]
    with a_run() as run:
        benchmark.run(run, cases, samplers, steps=20, device="cpu")
        found = lines(run)
        assert list(found) == [case.unit for case in cases]
        benchmark.run(run, cases, samplers, steps=20, device="cpu")  # everything is done
        assert lines(run) == found
    for entry in found.values():
        assert entry["as_launched"] is True
        assert entry["as_whole"] is True
        assert {"prepare_s", "mib", "load"} <= entry.keys()
        assert min(entry["ms"], entry["launched_ms"]) > 0
        assert entry["after"] < entry["before"]
    assert run.record.status == "done"
    assert (run.directory / "measures.csv").read_text().count("\n") == 1  # a time is not a measure of the model


def test_a_training_that_does_not_repeat_is_noticed() -> None:
    class Forgets:
        """It draws from the generator that everybody shares, and not from the one that it receives."""

        def batch(self, size: int, pairing: Pairing, generator: torch.Generator) -> Batch:
            del generator
            x = torch.randn(size, 69, 16)
            return Batch(x, torch.zeros(size, dtype=torch.long), 1, target=torch.zeros(size))

    case = small("trend", "supervised")
    found = benchmark.measure(case, Forgets(), steps=1, cut=5, device="cpu")
    assert found["as_launched"] is False


def test_without_a_gpu_there_is_nothing_to_measure(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit):
        benchmark.main([])
    assert "cannot see a GPU" in capsys.readouterr().err
    assert not list(Path("runs").iterdir())
