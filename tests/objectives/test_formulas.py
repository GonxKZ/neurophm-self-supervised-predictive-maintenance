"""The terms of the losses, against accounts that can be done by hand."""

import math

import pytest
import torch
from torch import Tensor
from torch.nn import functional as F

from neurophm.objectives.contrastive import info_nce
from neurophm.objectives.latent_forecast import centre, sigreg, vicreg
from neurophm.objectives.temporal_contrastive import closeness, soft_info_nce
from neurophm.objectives.variational_autoencoder import divergence
from neurophm.objectives.virtual_adversarial import disagreement


def test_sigreg_gives_the_values_of_the_design() -> None:
    """Those of 512 vectors of 64, with the same draws and in the same order."""
    generator = torch.Generator().manual_seed(0)

    def value(z: Tensor) -> float:
        return sigreg(z, 256, generator).item()

    normal = torch.randn(512, 64, generator=generator)
    assert value(normal) == pytest.approx(1.2, rel=0.05)
    assert value(0.1 * normal) == pytest.approx(201, rel=0.05)
    assert value(torch.zeros(512, 64)) == pytest.approx(209, rel=0.05)
    flat = normal[:, :4] @ torch.randn(4, 64, generator=generator)  # it only varies in four directions
    assert value(flat) == pytest.approx(118, rel=0.05)
    bearing = torch.randint(0, 12, (512,), generator=generator)
    identity = 3 * torch.randn(12, 64, generator=generator)[bearing] + 0.1 * normal
    identity = identity / identity.std(0)
    assert value(identity) == pytest.approx(45, rel=0.05)
    assert value(centre(identity, bearing, 12)) == pytest.approx(208, rel=0.05)


def test_the_code_that_only_knows_the_bearing_pays_a_quarter_of_the_collapse() -> None:
    """The table of docs/preentrenamiento.md, over twenty draws. It is why there is a centred variant."""
    rows: list[list[float]] = []
    for seed in range(20):
        generator = torch.Generator().manual_seed(seed)
        normal = torch.randn(512, 64, generator=generator)
        bearing = torch.randint(0, 12, (512,), generator=generator)
        identity = 3 * torch.randn(12, 64, generator=generator)[bearing] + 0.1 * normal
        identity = identity / identity.std(0)
        cases = (normal, identity, centre(identity, bearing, 12))
        rows.append([sigreg(z, 512, generator).item() for z in cases])
    values = torch.tensor(rows)
    torch.testing.assert_close(values.mean(0), torch.tensor([1.1, 53, 208.2]), rtol=0.05, atol=0)
    torch.testing.assert_close(values.std(0), torch.tensor([0.1, 5, 0.1]), rtol=0, atol=0.5)
    # When all of them are the same vector it does not depend on the draw
    assert sigreg(torch.zeros(512, 64), 512, torch.Generator()).item() == pytest.approx(209.4, abs=0.05)


def test_vicreg_adds_what_each_component_lacks_and_what_two_of_them_share() -> None:
    flat = torch.tensor([[0.0, 5.0], [2.0, 5.0]])
    # The first component has a variance of 2, which is enough, and the second one has none: its deviation counts as
    # sqrt(1e-4) = 0.01, so it lacks 0.99 and the mean of both is 0.495. Nothing is shared
    assert vicreg(flat).item() == pytest.approx(25 * 0.495)
    copied = torch.tensor([[1.0, 1.0], [-1.0, -1.0]])
    # Both vary enough and are the same one: their covariance is 2, it is there twice, and 2 * 2 ** 2 / 2 is 4
    assert vicreg(copied).item() == pytest.approx(4)
    assert vicreg(copied + 3).item() == pytest.approx(4)  # the mean does not count


def test_info_nce_is_the_logarithm_of_the_share_of_the_partner() -> None:
    similarity = torch.tensor([[math.log(2), 0.0], [0.0, math.log(3)]])  # shares of 2/3 and 3/4
    assert info_nce(similarity).item() == pytest.approx(math.log(2) / 2)
    assert info_nce(torch.zeros(8, 8)).item() == pytest.approx(math.log(8))


def test_the_weight_of_a_pair_falls_with_the_minutes_between_them() -> None:
    minute = torch.tensor([5.0, 5.0 + 10 * math.log(3), 5.0 + 10 * math.log(7)])
    expected = torch.tensor([[1, 1 / 2, 1 / 4], [1 / 2, 1, 0.6], [1 / 4, 0.6, 1]])  # 2 / (1 + exp(minutes / 10))
    torch.testing.assert_close(closeness(minute, sharpness=0.1), expected)


def test_soft_info_nce_weighs_each_candidate_and_forgets_the_rest() -> None:
    similarity = torch.tensor([[math.log(2), 0.0, 9.0], [0.0, math.log(2), 9.0], [9.0, 9.0, 0.0]])
    weight = torch.tensor([[1, 0.5, 0.7], [0.5, 1, 0.7], [0.7, 0.7, 1]])
    bearing = torch.tensor([0, 0, 1])
    one = -(math.log(2 / 3) + 0.5 * math.log(1 / 3)) / 1.5
    alone = 0.0  # the only row of its bearing: its partner is the only candidate
    value = soft_info_nce(similarity, weight, bearing[:, None] == bearing)
    assert value.item() == pytest.approx((one + one + alone) / 3)


def test_the_divergence_of_a_code_is_that_of_two_normals() -> None:
    mean, log_variance = torch.tensor([[1.0, 0.0], [0.0, 0.0]]), torch.tensor([[0.0, math.log(4)], [0.0, 0.0]])
    expected = torch.tensor([(1 + 4 - 1 - math.log(4)) / 2, 0.0])
    torch.testing.assert_close(divergence(mean, log_variance), expected)


def test_the_disagreement_of_two_answers_is_their_divergence() -> None:
    quarter, half = torch.tensor([[0.0, math.log(3)]]), torch.zeros(1, 2)
    expected = math.log(1 / 2) / 4 + 3 * math.log(3 / 2) / 4
    assert disagreement(quarter, half).item() == pytest.approx(expected)
    assert disagreement(half, half).item() == 0
    given = torch.randn(4, 3, generator=torch.Generator().manual_seed(0))
    other = given + 1  # the same answer: only the differences between classes count
    torch.testing.assert_close(disagreement(given, other), torch.zeros(4), atol=1e-6, rtol=0)
    entropy = -(F.softmax(given, 1) * F.log_softmax(given, 1)).sum(1)
    torch.testing.assert_close(disagreement(given, torch.zeros(4, 3)), math.log(3) - entropy)
