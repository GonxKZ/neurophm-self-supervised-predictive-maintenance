"""A training that is cut and goes on gives the same weights, down to the last bit."""

import json
from collections.abc import Callable, Mapping
from pathlib import Path

import pytest
import torch
from torch import Tensor

from neurophm.config import UserError
from neurophm.contracts.nn import Batch, Objective, Pairing
from neurophm.training import fit as loop
from neurophm.training.checkpoints import load_training, save_training
from neurophm.training.fit import fit
from neurophm.training.step import Plan, Trainer
from training.toys import Forgetful, Waves, make_objective, same, weights

PLAN = Plan(steps=10, batch=16, rate=1e-2)


def make_trainer(seed: int = 0) -> Trainer:
    """One where everything that a checkpoint has to keep changes the weights.

    The sampler draws from its own generator, the encoder from the common one, and the target comes from a slow copy.
    """
    objective = make_objective("latent_forecast", seed, {"target": "slow_copy", "momentum": 0.5}, Forgetful)
    return Trainer(objective, Waves(), PLAN, torch.Generator().manual_seed(0))


@pytest.fixture(scope="module")
def whole() -> dict[str, Tensor]:
    """The weights of a training that nobody has cut."""
    trainer = make_trainer()
    torch.manual_seed(5)
    trainer.advance(PLAN.steps)
    return weights(trainer.objective)


def cut_at(step: int, path: Path) -> None:
    trainer = make_trainer()
    torch.manual_seed(5)
    trainer.advance(step)
    save_training(trainer, path)


def finished_from(path: Path) -> dict[str, Tensor]:
    """What another process would do: its networks start with other weights and its generators somewhere else."""
    trainer = make_trainer(seed=1)
    torch.manual_seed(6)
    load_training(trainer, path)
    trainer.advance(PLAN.steps)
    return weights(trainer.objective)


@pytest.mark.parametrize("step", range(1, 10))
def test_a_cut_at_any_step_changes_nothing(step: int, tmp_path: Path, whole: dict[str, Tensor]) -> None:
    cut_at(step, tmp_path / "training.pt")
    assert same(finished_from(tmp_path / "training.pt"), whole)


@pytest.mark.parametrize("part", ["own", "cpu"])
def test_the_checkpoint_needs_each_of_its_generators(part: str, tmp_path: Path, whole: dict[str, Tensor]) -> None:
    path = tmp_path / "training.pt"
    cut_at(4, path)
    state = torch.load(path, weights_only=True)
    assert set(state["generators"]) == {"own", "cpu"}  # and "cuda" where there is one
    state["generators"][part] = torch.Generator().manual_seed(0 if part == "own" else 6).get_state()  # as if forgotten
    torch.save(state, path)
    assert not same(finished_from(path), whole)


@pytest.mark.parametrize("part", ["objective", "optimiser"])
def test_the_checkpoint_needs_the_weights_and_the_optimiser(
    part: str, tmp_path: Path, whole: dict[str, Tensor]
) -> None:
    path = tmp_path / "training.pt"
    cut_at(4, path)
    state = torch.load(path, weights_only=True)
    other = make_trainer(seed=1)
    other.advance(1)
    state[part] = other.state()[part]
    torch.save(state, path)
    assert not same(finished_from(path), whole)


class Turns:
    """A clock that says that the turn is over after it has been asked a number of times."""

    def __init__(self, questions: int) -> None:
        self.left = questions

    def __call__(self) -> bool:
        self.left -= 1
        return self.left <= 0


def never() -> bool:
    return False


def run(
    folder: Path,
    time_is_up: Callable[[], bool] = never,
    log: Callable[[int, Mapping[str, float]], None] | None = None,
    *,
    seed: int = 0,
    plan: Plan = PLAN,
    objective: Objective | None = None,
) -> tuple[bool, dict[str, Tensor]]:
    objective = objective or make_objective("latent_forecast", make_encoder=Forgetful)
    ended = fit(objective, Waves(), plan, seed, folder=folder, time_is_up=time_is_up, log=log)
    return ended, weights(objective)


def test_a_training_by_turns_gives_the_same_as_one_without_them(tmp_path: Path) -> None:
    noted: dict[str, list[tuple[int, str]]] = {"whole": [], "turns": []}

    def log_to(name: str) -> Callable[[int, Mapping[str, float]], None]:
        return lambda step, values: noted[name].append((step, json.dumps(dict(values))))

    ended, expected = run(tmp_path / "whole", log=log_to("whole"))
    assert ended
    folder = tmp_path / "turns"
    for turn in (3, 1, 4):
        assert not run(folder, Turns(turn), log_to("turns"))[0]
        assert [path.name for path in folder.iterdir()] == ["training.pt"]
    ended, found = run(folder, never, log_to("turns"))
    assert ended
    assert same(found, expected)
    assert noted["turns"] == noted["whole"]
    assert [step for step, _ in noted["whole"]] == list(range(1, 11))
    assert not list(folder.iterdir())  # nobody needs the checkpoint any more


def test_the_end_of_the_turn_does_not_interrupt_a_training_that_has_ended(tmp_path: Path) -> None:
    assert run(tmp_path, Turns(10))[0]


def test_a_process_that_dies_only_loses_the_last_moments(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, expected = run(tmp_path / "whole")
    monkeypatch.setattr(loop, "SECONDS", 0.0)
    steps: list[int] = []

    def die(step: int, _values: Mapping[str, float]) -> None:
        steps.append(step)
        if len(steps) == 7:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run(tmp_path / "cut", log=die)
    ended, found = run(tmp_path / "cut", log=die)
    assert ended
    assert same(found, expected)
    assert steps == [1, 2, 3, 4, 5, 6, 7, 7, 8, 9, 10]


def test_a_long_training_is_not_noted_at_every_step(tmp_path: Path) -> None:
    steps: list[int] = []
    objective = make_objective("time_gap", make_encoder=Forgetful)
    run(tmp_path, log=lambda step, _: steps.append(step), plan=Plan(steps=151, batch=2), objective=objective)
    assert steps == [*range(3, 151, 3), 151]  # about fifty times, and always the last one


def test_the_seed_is_the_only_randomness_of_a_training(tmp_path: Path) -> None:
    def trained(seed: int, before: int) -> dict[str, Tensor]:
        objective = make_objective("latent_forecast", make_encoder=Forgetful)
        torch.manual_seed(before)  # what was drawn before the training does not matter
        return run(tmp_path, seed=seed, objective=objective)[1]

    assert same(trained(1, before=1), trained(1, before=2))
    assert not same(trained(1, before=1), trained(2, before=1))


@pytest.mark.parametrize(
    ("seed", "plan"),
    [(1, PLAN), (0, Plan(steps=10, batch=16, rate=2e-2)), (0, Plan(steps=20, batch=16, rate=1e-2))],
    ids=["seed", "rate", "steps"],
)
def test_the_checkpoint_of_another_training_is_rejected(seed: int, plan: Plan, tmp_path: Path) -> None:
    run(tmp_path, Turns(3))
    with pytest.raises(UserError, match=r"training\.pt belongs to a training with another (seed|plan)"):
        run(tmp_path, seed=seed, plan=plan)


def test_a_loss_that_is_not_a_number_stops_the_training(tmp_path: Path) -> None:
    class Broken(Waves):
        def batch(self, size: int, pairing: Pairing, generator: torch.Generator) -> Batch:
            batch = super().batch(size, pairing, generator)
            return Batch(batch.x * torch.nan, batch.bearing, batch.bearings)

    objective = make_objective("masked_autoencoder")
    with pytest.raises(FloatingPointError, match="reconstruction is nan at step 1"):
        fit(objective, Broken(), PLAN, 0, folder=tmp_path, time_is_up=never)
    assert not list(tmp_path.iterdir())
