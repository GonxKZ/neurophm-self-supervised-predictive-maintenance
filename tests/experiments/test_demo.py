"""The whole path in small, from invented signals to the answer for a bearing that no model has seen."""

import csv
import json
import logging
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import Tensor

from neurophm.cli import main
from neurophm.contracts.assessment import Assessment
from neurophm.contracts.health import HealthRules
from neurophm.contracts.life import to_log
from neurophm.contracts.nn import Batch, Objective, Pairing, Sampler
from neurophm.datasets._cases import make_cases
from neurophm.datasets._features import read_features
from neurophm.datasets._store import Store
from neurophm.experiments import demo
from neurophm.files import sha256_of
from neurophm.life.rms_line import Params, build
from neurophm.runs import all_runs, read_run
from neurophm.serving.bundle import Bundle
from neurophm.signal.windows import windows
from neurophm.training.step import Plan, Trainer

SMALL = """
seeds = [0]
minutes = 60

[experiment]
name = "demo"

[experiment.params]
data = { bearings = 6, least_minutes = 120, most_minutes = 125, seconds = 0.1 }
network = { name = "patch_transformer", params = { patch = 256, width = 16, depth = 1 } }
objective = { name = "masked_autoencoder" }
plan = { steps = 6, batch = 8 }
"""


def order(folder: Path, old: str = "", new: str = "") -> list[str]:
    """What runs a small demonstration, with one part of its configuration changed."""
    assert old in SMALL
    (folder / "small.toml").write_text(SMALL.replace(old, new))
    return ["experiment", str(folder / "small.toml")]


@pytest.fixture(scope="module", autouse=True)
def _runs(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("NEUROPHM_RUNS", str(tmp_path_factory.mktemp("runs")))
        yield


@pytest.fixture(scope="module")
def finished(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The folder of a run that nobody has cut."""
    assert main(order(tmp_path_factory.mktemp("configuration"))) == 0
    return all_runs()[-1][0]


def test_the_answer_for_a_new_bearing_has_a_median_and_a_bound(finished: Path) -> None:
    answer = Assessment.model_validate_json((finished / "model" / "expected.json").read_bytes())
    assert (answer.installation_id, answer.anomaly.status, answer.anomaly.alarm) == ("synthetic/6", "ok", True)
    assert answer.anomaly.alarm_since is not None
    assert (answer.acquired_at - answer.anomaly.alarm_since).total_seconds() == 600
    life = answer.remaining_life
    assert life.status == "ok"
    assert life.median_h is not None
    assert life.low_h is not None
    assert 0 < life.low_h <= life.median_h
    assert (life.coverage, life.holds_above_h) == (0.8, 0.5)


def test_no_line_has_seen_the_bearing_that_it_is_asked_about(finished: Path) -> None:
    manifest = Bundle.load(finished / "model").manifest
    known = tuple(f"synthetic/{number}" for number in range(1, 6))
    assert manifest.trained_on == known
    assert manifest.life is not None

    store = Store("synthetic", finished / "data")
    cases = make_cases(store, known, HealthRules(version=1), read_features(store, "levels"))
    estimator = build(Params())
    assert manifest.life.point == estimator.fit(cases, seed=0).head()
    assert len(manifest.life.members) == len(cases)
    for left_out, member in zip(cases, manifest.life.members, strict=True):
        line = estimator.fit([case for case in cases if case is not left_out], seed=0)
        assert member.head == line.head()
        left = left_out.ending.remaining(left_out.trajectory.minutes)
        excess = line.predict(left_out.trajectory)[:, 0] - to_log(left)
        assert member.margins == (pytest.approx(np.nanmax(excess[left >= 30])),)


def test_the_encoder_learns_from_the_known_bearings_and_is_measured_on_the_new_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The answer does not use the encoder, so nothing else would notice a leak: its error would just look better."""
    trainers: list[Trainer] = []

    class Watched(Trainer):
        def __init__(self, objective: Objective, sampler: Sampler, plan: Plan, generator: torch.Generator) -> None:
            super().__init__(objective, sampler, plan, generator)
            trainers.append(self)

    monkeypatch.setattr(demo, "Trainer", Watched)
    assert main(order(tmp_path)) == 0
    folder = all_runs()[-1][0]
    store = Store("synthetic", folder / "data")
    cut = {f"synthetic/{number}": list[Tensor]() for number in range(1, 7)}
    for row, bearing in enumerate(store.table["bearing"]):
        cut[bearing] += torch.from_numpy(windows(store.signal(row))).reshape(-1, 1, 2560)

    (trainer,) = trainers
    owner = {window.numpy().tobytes(): bearing for bearing, own in cut.items() for window in own}
    taught = trainer.sampler.batch(2000, Pairing.NONE, torch.Generator().manual_seed(0)).x  # there are about 1,200
    assert {owner[window.numpy().tobytes()] for window in taught} == {f"synthetic/{number}" for number in range(1, 6)}

    new = torch.stack(cut["synthetic/6"])
    batch = Batch(new, torch.zeros(len(new), dtype=torch.long), bearings=1)
    with torch.no_grad():
        error = trainer.objective.losses(batch, torch.Generator().manual_seed(0))["reconstruction"].item()
    with (folder / "measures.csv").open(encoding="utf-8") as file:
        measured = {
            row["bearing"]: float(row["value"]) for row in csv.DictReader(file) if row["metric"] == "reconstruction"
        }
    assert measured == {"synthetic/6": pytest.approx(error)}


def test_the_measures_are_those_of_the_encoder_and_of_the_line(finished: Path) -> None:
    with (finished / "measures.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert {(row["method"], row["split"], row["bearing"]) for row in rows} == {
        ("masked_autoencoder", "demo", "*"),
        ("masked_autoencoder", "demo", "synthetic/6"),
        ("rms_line", "demo", "synthetic/6"),
    }
    values = {(row["method"], row["metric"]): float(row["value"]) for row in rows}
    # 4112 in the projection, 160 in the positions, 3280 in the layer and 32 in the last normalisation
    assert values["masked_autoencoder", "parameters"] == 7584
    assert 0.5 < values["masked_autoencoder", "reconstruction"] < 1.5  # 1 is what an empty answer gets
    assert values["rms_line", "mae_256"] > 0

    lines = [json.loads(line) for line in (finished / "metrics.jsonl").read_text().splitlines()]
    assert [(line["unit"], line["step"]) for line in lines] == [("masked_autoencoder/seed-0", k) for k in range(1, 7)]
    assert all(line["reconstruction"] > 0 for line in lines)


def test_the_run_knows_every_value_that_it_used(finished: Path) -> None:
    record = read_run(finished)
    text = (finished / "run.json").read_text()
    params = json.loads(text)["config"]["experiment"]["params"]
    assert params["network"]["params"] == {"patch": 256, "width": 16, "depth": 1, "heads": 4, "activation": "gelu"}
    assert params["objective"]["params"] == {"hidden": 0.7, "decoder_width": 64, "decoder_depth": 2}
    assert params["plan"] == {
        "steps": 6,
        "batch": 8,
        "rate": 0.0005,
        "decay": 0.05,
        "warmup": 0.1,
        "floor": 0.01,
        "clip": 1.0,
    }
    assert (params["data"]["lost_sensor"], params["health"]["ratio"], params["line"]["spread"]) == (0, 1.5, 1.28)
    assert str(Path.home()) not in text
    assert set(record.data.inputs) == {"synthetic", "synthetic/levels"}
    model = finished / "model"
    assert record.artifacts == {
        f"model/{name}": sha256_of(model / name) for name in ("manifest.json", "history.json", "expected.json")
    }


def test_the_same_order_gives_the_same_measures_even_if_it_is_cut(finished: Path, tmp_path: Path) -> None:
    whole = (finished / "measures.csv").read_bytes()
    torch.set_num_threads(torch.get_num_threads() + 1)  # nor do they depend on the cores that are free
    assert main(order(tmp_path)) == 0
    assert (all_runs()[-1][0] / "measures.csv").read_bytes() == whole
    cut = order(tmp_path, "minutes = 60", "minutes = 1e-9")
    assert [main(cut), main(cut)] == [75, 0]  # each turn does one unit of work
    directory, record = all_runs()[-1]
    assert record is not None
    assert (record.status, record.time.resumed) == ("done", 1)
    assert (directory / "measures.csv").read_bytes() == whole


def test_another_seed_gives_another_encoder_and_the_same_line(finished: Path, tmp_path: Path) -> None:
    assert main(order(tmp_path, "seeds = [0]", "seeds = [1]")) == 0
    first, second = finished / "units", all_runs()[-1][0] / "units"
    error = "masked_autoencoder/seed-{}.csv"
    assert (second / error.format(1)).read_text() != (first / error.format(0)).read_text().replace(",0,demo", ",1,demo")
    assert (second / "rms_line.csv").read_text() == (first / "rms_line.csv").read_text().replace(",0,demo", ",1,demo")


def test_it_shows_the_answer_and_what_really_happened(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    assert main(order(tmp_path)) == 0
    answer = Assessment.model_validate_json((all_runs()[-1][0] / "model" / "expected.json").read_bytes())
    shown = next(message for message in caplog.messages if message.startswith("{"))
    assert json.loads(shown) == answer.model_dump(mode="json", exclude={"trend"}, exclude_none=True)
    assert "synthetic/6 lasted another" in caplog.messages[-1]


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("bearings = 6", "bearings = 2", "at least three bearings"),
        ('name = "masked_autoencoder"', 'name = "latent_forecast"', "latent_forecast needs pairs of windows"),
        ('"patch_transformer", params = { patch = 256, width = 16, depth = 1 }', '"gru"', "works with patches"),
        ("patch = 256", "patch = 4096", "a patch of 4096 does not fit in a sequence of 2560"),
        ("patch = 256", "patch = 2560", "leaves nothing to rebuild"),
        ("seconds = 0.1", "seconds = 0.05", "a record of 0.05 s at 25600 Hz does not fill a window of 0.1 s"),
        ("seconds = 0.1", "seconds = 0.1, rate_hz = 12345", "a record of 0.1 s at 12345 Hz does not fill a window"),
        ("seeds = [0]", "seeds = [0, 0]", "a seed is repeated"),
    ],
)
def test_what_it_cannot_do_is_explained_before_there_is_a_run(
    tmp_path: Path, old: str, new: str, message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    before = len(all_runs())
    assert main(order(tmp_path, old, new)) == 1
    error = capsys.readouterr().err
    assert message in error
    assert error.count("\n") == 1, "one line, without a traceback"
    assert len(all_runs()) == before
