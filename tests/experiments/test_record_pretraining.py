"""Pretraining from a file: which bearings reach the encoder, what is left on disk, and the same result by turns."""

import csv
import json
import logging
from collections.abc import Iterator, Mapping
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from neurophm.cli import main
from neurophm.components import create
from neurophm.config import UserError, read_toml
from neurophm.contracts.nn import Objective, Pairing, Sampler, TokenEncoder
from neurophm.contracts.runs import ExperimentFile
from neurophm.datasets._store import Store, StoreWriter
from neurophm.experiments import record_pretraining
from neurophm.experiments.record_pretraining import RecordPretraining
from neurophm.files import sha256_of
from neurophm.runs import all_runs, read_run
from neurophm.signal.windows import windows
from neurophm.training.checkpoints import load_encoder
from neurophm.training.step import best_device
from support import ROW

CONFIGS = Path(__file__).parent.parent.parent / "configs" / "pretraining"
SPLITS = """
version = 1
cuts = {}

[pretraining]
train = ["ims/1", "femto/1_1"]
validation = ["femto/1_2"]
never = ["ims/2", "femto/1_3"]
weights = { ims = 0.75, femto = 0.25 }

[[tasks.femto-life]]
name = "official"
train = ["femto/1_1", "femto/1_2"]
validation = ["ims/1"]
test = ["femto/1_3"]

[[tasks.mixed]]
name = "one"
train = ["ims/2", "femto/1_2"]
validation = []
test = ["femto/1_3"]
"""
SMALL = """
seeds = [0, 1]

[experiment]
name = "record_pretraining"

[experiment.params]
objective = { name = "masked_autoencoder" }
network = { name = "patch_transformer", params = { patch = 256, width = 16, depth = 1 } }
plan = { steps = 4, batch = 8 }
"""


@pytest.fixture(scope="module")
def data(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """IMS has two bearings on the shaft of each trial, and FEMTO has one."""
    folder = tmp_path_factory.mktemp("data")
    rng = np.random.default_rng(0)
    trials: dict[str, dict[str, tuple[str, ...]]] = {
        "ims": {"1": ("ims/1-1", "ims/1-2"), "2": ("ims/2-1", "ims/2-2")},
        "femto": {name: (f"femto/{name}",) for name in ("1_1", "1_2", "1_3")},
    }
    for dataset, own in trials.items():
        writer = StoreWriter(dataset, folder)
        for trial, bearings in own.items():
            row = replace(ROW, trial=trial, samples=5120, rate_hz=25600.0)
            rows = [
                replace(row, bearing=bearing, index=k, row=k, minute=float(k), columns=(c,), channels=("h",))
                for c, bearing in enumerate(bearings)
                for k in range(6)
            ]
            writer.trial(trial, rng.normal(size=(6, 5120, len(bearings))).astype(np.float32), rows)
        writer.close()
    return folder


@pytest.fixture(autouse=True)
def _place(data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NEUROPHM_DATA", str(data))
    (tmp_path / "protocol").mkdir()
    (tmp_path / "protocol" / "splits.toml").write_text(SPLITS)
    threads = torch.get_num_threads()
    yield
    torch.set_num_threads(threads)


def order(*lines: str, minutes: float | None = None) -> list[str]:
    """What runs a small pretraining, with more parameters if there are any."""
    turn = "" if minutes is None else f"minutes = {minutes}\n"
    Path("small.toml").write_text(turn + SMALL + "\n".join(lines))
    return ["experiment", "small.toml"]


def last_run() -> Path:
    return all_runs()[-1][0]


def test_it_leaves_an_encoder_of_each_seed_with_what_it_has_seen(data: Path, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    assert main(order()) == 0
    assert "pretraining: 3 bearings of ims and femto" in caplog.messages  # two of them behind the name of a trial
    folder = last_run()
    record = read_run(folder)
    names = {f"encoders/seed-{seed}/{name}" for seed in (0, 1) for name in ("encoder.json", "encoder.safetensors")}
    assert record.artifacts == {name: sha256_of(folder / name) for name in names}
    assert {path.relative_to(folder).as_posix() for path in (folder / "encoders").rglob("*.*")} == names
    assert record.data.inputs == {name: Store(name, data).sha256 for name in ("ims", "femto")}
    card = json.loads((folder / "encoders/seed-0/encoder.json").read_text())
    assert card["seen"] == ["femto/1_1", "ims/1", "ims/1-1", "ims/1-2"]
    assert len({record.artifacts[f"encoders/seed-{seed}/encoder.safetensors"] for seed in (0, 1)}) == 2
    encoder = load_encoder(folder / "encoders/seed-0", unseen=["ims/2", "femto/1_2"])
    assert isinstance(encoder, TokenEncoder)
    assert (encoder.length, encoder.patch, encoder.width) == (2560, 256, 16)
    with pytest.raises(UserError, match=r"trained with ims/1-2, which"):
        load_encoder(folder / "encoders/seed-0", unseen=["ims/1-2"])

    with (folder / "measures.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert [(row["method"], row["seed"], row["split"], row["bearing"], row["metric"]) for row in rows] == [
        ("masked_autoencoder", seed, "pretraining", "*", metric)
        for seed in "01"
        for metric in ("parameters", "reconstruction")
    ]
    # Noise with a mean square of one, and a network that has learnt nothing
    assert all(0.8 < float(row["value"]) < 1.5 for row in rows if row["metric"] == "reconstruction")
    lines = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()]
    assert [(line["unit"], line["step"]) for line in lines] == [(f"seed-{s}", k) for s in (0, 1) for k in (1, 2, 3, 4)]


def test_by_turns_it_gives_the_same_bytes() -> None:
    assert main(order()) == 0
    whole = last_run()
    turns = [main(order(minutes=1e-9)) for _ in range(7)]
    assert turns == [75] * 6 + [0]  # one step in each turn, and the first one of a seed in that of the last of another
    cut = last_run()
    assert cut != whole
    assert read_run(cut).time.resumed == 6
    assert read_run(cut).artifacts == read_run(whole).artifacts
    assert (cut / "measures.csv").read_bytes() == (whole / "measures.csv").read_bytes()
    assert (cut / "metrics.jsonl").read_bytes() == (whole / "metrics.jsonl").read_bytes()
    assert not list(cut.rglob("*.pt"))


@pytest.mark.parametrize(
    ("lines", "trains"),
    [
        ([], {"ims/1-1": 0.375, "ims/1-2": 0.375, "femto/1_1": 0.25}),
        (['fold = "femto-life/official"'], {"femto/1_1": 0.5, "femto/1_2": 0.5}),
        (['fold = "mixed/one"'], dict.fromkeys(("ims/2-1", "ims/2-2", "femto/1_2"), 1 / 3)),
        (
            ["datasets = { ims = 1, femto = 3 }", 'without = ["ims/1", "femto/1_2"]'],
            {"ims/2-1": 0.125, "ims/2-2": 0.125, "femto/1_1": 0.375, "femto/1_3": 0.375},
        ),
    ],
    ids=["pretraining", "fold", "fold with a whole trial", "datasets"],
)
def test_only_the_bearings_that_were_chosen_reach_the_encoder(
    lines: list[str], trains: Mapping[str, float], data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A leak would not be an error, only a better result."""
    samplers: list[Sampler] = []

    def spy(objective: Objective, sampler: Sampler, *_args: object, **_more: object) -> bool:
        samplers.append(sampler)
        return True

    monkeypatch.setattr(record_pretraining, "fit", spy)
    assert main(order(*lines)) == 0
    owner: dict[bytes, str] = {}
    for store in (Store("ims", data), Store("femto", data)):
        for row, bearing in enumerate(store.table["bearing"]):
            owner |= {first_values(window): bearing for window in windows(store.signal(row)).reshape(-1, 2560)}
    generator = torch.Generator(best_device()).manual_seed(0)
    drawn = samplers[0].batch(8000, Pairing.NONE, generator).x[:, 0].cpu().numpy()
    found = [owner[first_values(window)] for window in drawn]
    assert {name: found.count(name) / 8000 for name in set(found)} == pytest.approx(trains, abs=0.03)


def first_values(window: np.ndarray[tuple[int, ...], np.dtype[np.float32]]) -> bytes:
    """Enough to tell a window from the others once it has been in 16 bits."""
    return np.round(window[:8], 2).tobytes()


@pytest.mark.parametrize(
    ("lines", "message"),
    [
        (
            ['fold = "femto-life/other"'],
            "no fold 'femto-life/other' in protocol/splits.toml; there are femto-life/official, mixed/one",
        ),
        (["datasets = { ims = 1 }", 'without = ["ims/1_1"]'], "ims has no bearing 'ims/1_1'"),  # and nobody is left in
        (["datasets = { ims = 1, femto = 1 }", 'without = ["ims/1", "ims/2"]'], "none of the bearings is of ims"),
        (["datasets = { ims = 1 }", 'without = ["femto/1_1"]'], "femto/1_1 cannot be left out of ims"),
        (['without = ["ims/1"]'], "`without` takes bearings away from `datasets`"),
        (
            ['fold = "femto-life/official"', "datasets = { ims = 1 }"],
            "from a fold or from whole datasets, not from both",
        ),
        (["datasets = { hust = 1 }"], "there are no converted files of 'hust'"),
    ],
)
def test_a_source_that_is_not_right_is_explained(
    lines: list[str], message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(order(*lines)) == 1
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(
    ("place", "lines"),
    [("never", []), ("test", ['fold = "femto-life/official"']), ("validation", ['fold = "femto-life/official"'])],
)
def test_a_bearing_that_will_score_or_calibrate_never_trains(
    place: str, lines: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    """The file names the trial on one side and one of its bearings on the other, so its own check cannot see it."""
    text = SPLITS.replace('train = ["femto/1_1", "femto/1_2"]', 'train = ["ims/1", "femto/1_2"]')
    if place == "never":
        text = SPLITS.replace('never = ["ims/2"', 'never = ["ims/1-2", "ims/2"')
    elif place == "test":
        text = text.replace('test = ["femto/1_3"]', 'test = ["ims/1-2"]').replace(
            'validation = ["ims/1"]', "validation = []"
        )
    else:
        text = text.replace('validation = ["ims/1"]', 'validation = ["ims/1-2"]')
    Path("protocol/splits.toml").write_text(text)
    assert main(order(*lines)) == 1
    assert "ims/1-2: kept to choose, calibrate or score, so an encoder cannot see it" in capsys.readouterr().err
    assert not list(Path("runs").rglob("*.safetensors"))


def test_the_files_of_the_repository_only_differ_in_their_objective() -> None:
    """Any other difference would pass for a merit of the objective."""
    files = {path.stem: read_toml(path, ExperimentFile) for path in CONFIGS.glob("*.toml")}
    objectives = {"autoencoder", "variational_autoencoder", "masked_modelling", "masked_autoencoder", "contrastive"}
    assert objectives | {"temporal_contrastive", "latent_forecast", "time_gap"} <= set(files)
    params = {name: create("experiments", file.experiment, RecordPretraining).params for name, file in files.items()}
    assert {name: own.objective.name for name, own in params.items()} == {name: name for name in files}
    assert len({file.seeds for file in files.values()}) == 1
    assert len({own.model_dump_json(exclude={"objective"}) for own in params.values()}) == 1
