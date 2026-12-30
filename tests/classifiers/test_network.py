"""A network with labels: from scratch or from a pretrained encoder, and with or without the rows that have no label."""

from collections import Counter
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from pydantic import JsonValue
from torch import nn

from neurophm.classifiers.network import labelled_sampler
from neurophm.components import create, resolve
from neurophm.config import Choice, UserError
from neurophm.contracts.arrays import Double
from neurophm.contracts.faults import ClassifierEstimator, Records
from neurophm.contracts.nn import Encoder, Pairing, required
from neurophm.training.checkpoints import save_encoder
from training.toys import NothingIsRead

NETWORK: dict[str, JsonValue] = {"name": "patch_transformer", "params": {"patch": 16, "width": 16, "depth": 1}}
PLAN: dict[str, JsonValue] = {"steps": 150, "batch": 32, "rate": 3e-3}


def make_records(bearings: Mapping[str, int], rows: int = 40, seed: int = 0) -> Records:
    """Trains of impacts at one of two rates, one for each class, and with their own noise in each bearing."""
    rng = np.random.default_rng(seed)
    inputs: list[Double] = []
    targets: list[int] = []
    names: list[str] = []
    for bearing, target in bearings.items():
        loudness = rng.uniform(0.2, 0.6)
        for _ in range(rows):
            window = loudness * rng.normal(size=128)
            window[rng.integers(0, 16) :: (32, 16)[target]] += 3
            inputs.append(window / np.sqrt(np.mean(window**2)))
            targets.append(target)
            names.append(bearing)
    return Records(
        np.array(inputs, dtype=np.float32)[:, None],
        np.array(targets),
        np.array(names),
        np.tile(np.arange(rows), len(bearings)),
        ("outer_race", "inner_race"),
    )


TRAIN = make_records({"a": 0, "b": 1, "c": 0, "d": 1})
VALIDATION = make_records({"e": 0, "f": 1}, seed=1)
TEST = make_records({"g": 0, "h": 1}, seed=2)


def answers(train: Records = TRAIN, seed: int = 0, validation: Records = VALIDATION, **params: JsonValue) -> Double:
    own: dict[str, JsonValue] = {} if "encoder" in params else {"network": NETWORK}
    choice = Choice(name="network", params={"plan": PLAN, **own, **params})
    return create("classifiers", choice, ClassifierEstimator).fit(train, validation, seed).probabilities(TEST.inputs)


def accuracy(probabilities: Double) -> float:
    return float((probabilities.argmax(1) == TEST.targets).mean())


def test_it_recognises_the_fault_of_bearings_that_it_has_not_seen() -> None:
    found = answers()
    assert found.shape == (80, 2)
    np.testing.assert_allclose(found.sum(axis=1), 1, atol=1e-12)
    assert accuracy(found) > 0.9
    np.testing.assert_array_equal(found, answers())
    assert not np.array_equal(found, answers(seed=1))


def hiding(records: Records, *bearings: str) -> Records:
    return replace(records, targets=np.where(np.isin(records.bearings, bearings), -1, records.targets))


def test_a_hidden_label_is_not_used() -> None:
    hidden = hiding(TRAIN, "c", "d")
    known = np.isin(TRAIN.bearings, ("a", "b"))
    few = Records(TRAIN.inputs[known], TRAIN.targets[known], TRAIN.bearings[known], TRAIN.records[known], TRAIN.classes)
    np.testing.assert_array_equal(answers(hidden), answers(few))
    adversary: dict[str, JsonValue] = {"radius": 0.2}
    assert not np.array_equal(answers(hidden, adversary=adversary), answers(few, adversary=adversary))  # VAT reads them


def test_every_class_weighs_the_same_and_so_does_each_of_its_bearings() -> None:
    """Three bearings of one class and one of the other, with very different numbers of rows."""
    many, few = make_records({"a": 0, "b": 0, "c": 0}, rows=10), make_records({"d": 1}, rows=200)
    more = make_records({"e": 0}, rows=300)
    parts = (many, few, more, hiding(make_records({"x": 1}, rows=50), "x"))
    records = Records(
        np.concatenate([part.inputs for part in parts]),
        np.concatenate([part.targets for part in parts]),
        np.concatenate([part.bearings for part in parts]),
        np.concatenate([part.records for part in parts]),
        many.classes,
    )
    sampler = labelled_sampler(records, "cpu", unlabelled=False)
    batch = sampler.batch(40_000, Pairing.NONE, torch.Generator().manual_seed(0))
    expected = dict(enumerate([1 / 8, 1 / 8, 1 / 8, 1 / 2, 1 / 8]))  # a, b, c, d and e. Nobody knows the label of x
    assert shares_of(batch.bearing) == pytest.approx(expected, abs=0.02)
    assert shares_of(required(batch.target, "target")) == pytest.approx({0: 0.5, 1: 0.5}, abs=0.02)
    assert batch.known is None or batch.known.all()

    batch = labelled_sampler(records, "cpu", unlabelled=True).batch(40_000, Pairing.NONE, torch.Generator())
    known = required(batch.known, "known")
    assert known.float().mean().item() == 0.5  # one half to learn from the labels and the other from every bearing
    assert shares_of(batch.bearing[~known]) == pytest.approx(dict.fromkeys(range(6), 1 / 6), abs=0.02)


@pytest.mark.parametrize("unlabelled", [False, True])
def test_no_batch_reads_the_value_of_a_tensor(*, unlabelled: bool) -> None:
    sampler = labelled_sampler(hiding(TRAIN, "c"), "cpu", unlabelled=unlabelled)
    with NothingIsRead():
        batch = sampler.batch(64, Pairing.NONE, torch.Generator())
    assert batch.x.shape == (64, 1, 128)


def shares_of(values: torch.Tensor) -> dict[int, float]:
    return {int(value): count / len(values) for value, count in Counter(values.numpy()).items()}


def pretrained(folder: Path, seen: list[str]) -> tuple[str, Encoder]:
    torch.manual_seed(3)
    choice = Choice.model_validate(NETWORK)
    encoder = create("networks", choice, Encoder, inputs=1, length=128)
    save_encoder(encoder, choice, seen, folder)
    return str(folder), encoder


def test_fine_tuning_starts_from_the_weights_that_were_saved(tmp_path: Path) -> None:
    folder, encoder = pretrained(tmp_path, ["ims/1"])
    still: dict[str, JsonValue] = {"steps": 1, "batch": 8, "rate": 1e-12}  # it does not have time to move
    from_file, scratch = answers(encoder=folder, plan=still), answers(plan=still)
    assert not np.allclose(from_file, scratch, atol=1e-2)
    torch.manual_seed(0)  # that of `answers`: the head of both starts the same, and only the encoder is another one
    copy = create("networks", Choice.model_validate(NETWORK), Encoder, inputs=1, length=128)
    copy.load_state_dict(encoder.state_dict())
    head = nn.Linear(16, 2)
    with torch.no_grad():
        expected = head(copy(torch.from_numpy(TEST.inputs))).double().softmax(1).numpy()
    np.testing.assert_allclose(from_file, expected, atol=1e-4)  # a GPU does not round like the processor
    assert accuracy(answers(encoder=folder)) > 0.9


def test_an_encoder_that_has_seen_the_bearings_that_choose_or_score_is_rejected(tmp_path: Path) -> None:
    folder, _ = pretrained(tmp_path, ["e", "hust/6204-inner"])
    with pytest.raises(UserError, match="was trained with e, which"):
        answers(encoder=folder)
    others = make_records({"y": 0, "z": 1})
    with pytest.raises(UserError, match="was trained with hust/6204-inner, which"):
        answers(validation=others, encoder=folder, unseen=["hust/6204-inner"])
    answers(validation=others, encoder=folder, unseen=["hust/6204-outer"], plan={"steps": 1})


def test_an_encoder_brings_its_own_network(tmp_path: Path) -> None:
    folder, _ = pretrained(tmp_path, [])
    with pytest.raises(UserError, match="an encoder already has its network"):
        answers(encoder=folder, network=NETWORK)
    written = resolve("classifiers", Choice(name="network")).params["network"]
    assert written == resolve("networks", Choice(name="patch_transformer")).model_dump(mode="json")
    assert resolve("classifiers", Choice(name="network", params={"encoder": folder})).params["network"] is None
    short = replace(TRAIN, inputs=TRAIN.inputs[..., :64])
    with pytest.raises(UserError, match=r"reads \[1, 128\] and the rows are \[1, 64\]"):
        answers(short, encoder=folder)


def test_what_cannot_be_learnt_from_is_rejected() -> None:
    with pytest.raises(UserError, match="there is no labelled row"):
        answers(hiding(TRAIN, "a", "b", "c", "d"))
    with pytest.raises(ValueError, match="on two sides"):
        answers(validation=TRAIN)
    broken = replace(
        TRAIN, inputs=np.where(np.arange(160)[:, None, None] == 7, np.nan, TRAIN.inputs).astype(np.float32)
    )
    with pytest.raises(ValueError, match="1 rows have values that are not numbers"):
        answers(broken)


def test_a_class_without_examples_keeps_its_place() -> None:
    three = replace(TRAIN, classes=("outer_race", "ball", "inner_race"), targets=np.where(TRAIN.targets == 1, 2, 0))
    choice = Choice(name="network", params={"network": NETWORK, "plan": PLAN})
    model = create("classifiers", choice, ClassifierEstimator).fit(three, replace(VALIDATION, classes=three.classes), 0)
    found = model.probabilities(TEST.inputs)
    assert found.shape == (80, 3)
    assert float((found.argmax(1) == 2 * TEST.targets).mean()) > 0.9


def test_a_row_without_a_column_for_its_sensor_is_read_as_one(tmp_path: Path) -> None:
    flat = replace(TRAIN, inputs=TRAIN.inputs[:, 0])
    choice = Choice(name="network", params={"network": NETWORK, "plan": {"steps": 3, "batch": 8}})
    fitted = [create("classifiers", choice, ClassifierEstimator).fit(rows, VALIDATION, 0) for rows in (TRAIN, flat)]
    one, other = fitted[0].probabilities(TEST.inputs), fitted[1].probabilities(TEST.inputs[:, 0])
    np.testing.assert_array_equal(one, other)
