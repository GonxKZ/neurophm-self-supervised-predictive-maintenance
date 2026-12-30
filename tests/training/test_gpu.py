"""What only a GPU can check: a step that is recorded and replayed, and the generator that all its networks share."""

import gc
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import Tensor

from neurophm.config import Choice
from neurophm.contracts.nn import Pairing, Sampler
from neurophm.datasets._store import StoreWriter
from neurophm.training.benchmark import Case, all_cases, make_samplers, new_trainer
from neurophm.training.checkpoints import load_training, save_training
from neurophm.training.fit import fit
from neurophm.training.records import record_sampler
from neurophm.training.step import Plan, Trainer
from support import ROW
from training.toys import Forgetful, Waves, make_objective, same, weights

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="it needs a GPU")

STEPS = 9
SMALL = {
    "record": Choice(name="patch_transformer", params={"patch": 256, "width": 16, "depth": 1}),
    "trend": Choice(name="patch_transformer", params={"patch": 1, "width": 16, "depth": 1}),
}


@pytest.fixture(scope="module")
def samplers(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Sampler]:
    return make_samplers(2, tmp_path_factory.mktemp("data"), "cuda")


@pytest.mark.parametrize("case", [case for case in all_cases() if case.batch == 256], ids=lambda case: case.unit)
def test_neither_recording_nor_a_cut_changes_the_weights(
    case: Case, samplers: dict[str, Sampler], tmp_path: Path
) -> None:
    case = replace(case, network=SMALL[case.level], batch=32)
    plan = Plan(steps=STEPS, batch=32, rate=1e-2)

    def begin(seed: int = 0, *, record: bool = True) -> Trainer:
        return new_trainer(case, samplers[case.level], plan, "cuda", seed, record=record)

    whole, launched = begin(), begin(record=False)
    initial = weights(whole.objective)
    whole.advance(STEPS)
    launched.advance(STEPS)
    assert whole.graph is not None
    assert launched.graph is None
    expected = weights(whole.objective)
    assert not same(expected, initial)
    assert same(weights(launched.objective), expected)
    for cut in (Trainer.WARM - 1, Trainer.WARM + 1, STEPS - 2):  # before it is recorded, then and some steps later
        first, second = begin(), begin(seed=1)
        first.advance(cut)
        save_training(first, tmp_path / "training.pt")
        load_training(second, tmp_path / "training.pt")
        second.advance(STEPS)
        assert same(weights(second.objective), expected), cut


def test_the_checkpoint_needs_the_generator_that_the_networks_share(tmp_path: Path) -> None:
    def begin(seed: int = 0) -> Trainer:
        objective = make_objective("latent_forecast", seed, make_encoder=Forgetful).cuda()
        torch.manual_seed(seed)
        return Trainer(objective, Waves(), Plan(steps=STEPS, batch=16), torch.Generator("cuda").manual_seed(0))

    def finished_from(path: Path) -> dict[str, Tensor]:
        trainer = begin(seed=1)
        load_training(trainer, path)
        trainer.advance(STEPS)
        return weights(trainer.objective)

    whole = begin()
    whole.advance(STEPS)
    path = tmp_path / "training.pt"
    first = begin()  # only now, because both draw from the same generator
    first.advance(6)
    save_training(first, path)
    assert same(finished_from(path), weights(whole.objective))
    state = torch.load(path, weights_only=True)
    assert set(state["generators"]) == {"own", "cpu", "cuda"}
    state["generators"]["cuda"] = torch.Generator("cuda").manual_seed(1).get_state()  # as if it had been forgotten
    torch.save(state, path)
    assert not same(finished_from(path), weights(whole.objective))


def test_a_training_gives_back_its_memory(tmp_path: Path) -> None:
    """Hundreds of them run one after another in the same process, each with the graph of its step."""

    def held() -> int:
        gc.collect()
        torch.cuda.empty_cache()
        return torch.cuda.memory_reserved()

    objective = make_objective("autoencoder", make_encoder=Forgetful).cuda()
    before = held()
    for _ in range(3):
        torch.cuda.reset_peak_memory_stats()
        assert fit(objective, Waves(), Plan(steps=STEPS, batch=2**18), 0, folder=tmp_path, time_is_up=lambda: False)
        assert torch.cuda.max_memory_reserved() - before > 2**26
        assert held() - before < 2**24


@pytest.mark.parametrize("pairing", Pairing)
def test_the_same_draw_gives_the_same_batch_as_on_the_processor(
    pairing: Pairing, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = np.random.default_rng(0)
    rows = [replace(ROW, trial="a", bearing="toy/a", index=k, row=k, minute=k * 2.5, samples=8) for k in range(50)]
    writer = StoreWriter("toy", tmp_path)
    writer.trial("a", rng.normal(size=(50, 8, 2)).astype(np.float32), rows)
    store = writer.close()
    draw = torch.rand(6, 500, generator=torch.Generator().manual_seed(0))

    def rand(*_size: int, device: torch.device, generator: torch.Generator) -> Tensor:
        assert generator.device.type == device.type
        return draw.to(device)

    monkeypatch.setattr(torch, "rand", rand)
    one, other = (
        record_sampler([(store, 1.0)], ["toy/a"], device, lambda signal: signal.samples.reshape(2, 2, 4)).batch(
            500, pairing, torch.Generator(device)
        )
        for device in ("cpu", "cuda")
    )
    for name in ("x", "bearing", "y", "gap", "minute"):
        expected, found = getattr(one, name), getattr(other, name)
        assert (expected is None) is (found is None), name
        if expected is not None:
            assert found.is_cuda
            assert torch.equal(found.cpu(), expected), name
