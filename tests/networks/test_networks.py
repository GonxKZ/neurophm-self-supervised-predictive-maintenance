"""What every network does at both levels of the model, with nothing else changed than its parameters."""

import pytest
import torch
from torch import Tensor

from networks.levels import LEVELS, NETWORKS, TREND, Level

both_levels = pytest.mark.parametrize("level", LEVELS, ids=lambda level: level.name)
every_network = pytest.mark.parametrize("name", NETWORKS)


def rows(level: Level, size: int) -> Tensor:
    return torch.randn(size, level.inputs, level.length, generator=torch.Generator().manual_seed(0))


@both_levels
@every_network
def test_its_size_is_the_one_agreed_and_all_of_it_learns(level: Level, name: str) -> None:
    torch.manual_seed(0)
    encoder = level.build(name)
    fewest, most = level.weights
    assert fewest <= sum(p.numel() for p in encoder.parameters()) <= most
    (encoder(rows(level, 4)) * torch.randn(encoder.width)).sum().backward()  # a plain sum is constant after a LayerNorm
    for weight, values in encoder.named_parameters():
        assert values.grad is not None, weight
        assert values.grad.any(), weight


@both_levels
@every_network
def test_every_step_of_the_sequence_counts(level: Level, name: str) -> None:
    """Also the last ones, which strides and pieces can leave out without a word."""
    torch.manual_seed(0)
    encoder = level.build(name)
    x = rows(level, 1).requires_grad_()
    (encoder(x) * torch.randn(encoder.width)).sum().backward()
    assert x.grad is not None
    assert (x.grad != 0).all()


@both_levels
@every_network
def test_the_vector_of_a_row_does_not_depend_on_the_others(level: Level, name: str) -> None:
    """Not even while it trains. A normalisation by batch would tell each bearing something about the rest."""
    torch.manual_seed(0)
    encoder = level.build(name)
    together = rows(level, 5)
    for training in (True, False):
        encoder.train(training)
        torch.testing.assert_close(encoder(together[1:2])[0], encoder(together)[1], rtol=1e-4, atol=1e-5)


@every_network
def test_a_trend_and_twice_that_trend_are_not_the_same(name: str) -> None:
    """The level of vibration says how worn the bearing is, and a normalisation can erase it."""
    torch.manual_seed(0)
    encoder, trend = TREND.build(name), rows(TREND, 8)
    once, twice = encoder(trend), encoder(2 * trend)
    assert ((twice - once).norm(dim=1) > 0.05 * once.norm(dim=1)).all()


@pytest.mark.parametrize("name", ["cnn1d", "resnet1d", "tcn"])
def test_without_normalising_the_vector_follows_a_level_that_was_never_seen(name: str) -> None:
    """A new bearing can vibrate more than all those it learnt from. Where something flattens it, the steps shrink."""
    torch.manual_seed(0)
    encoder, trend = TREND.build(name), rows(TREND, 8)
    two, four, eight = (encoder(times * trend) for times in (2, 4, 8))
    assert ((eight - four).norm(dim=1) > 1.5 * (four - two).norm(dim=1)).all()  # in a straight line it would be twice


@both_levels
@every_network
def test_it_never_reads_the_value_of_a_tensor(level: Level, name: str) -> None:
    """A step that is recorded once cannot decide by a value. The tensors of the device `meta` have none to read."""
    with torch.device("meta"):
        encoder = level.build(name)
        vectors = encoder(torch.empty(4, level.inputs, level.length))
    vectors.sum().backward()
    assert vectors.shape == (4, encoder.width)


@both_levels
@every_network
def test_it_is_traced_whole(level: Level, name: str) -> None:
    """`strict` follows the code of Python instruction by instruction, and fails where it would have to leave it."""
    encoder = level.build(name)
    free = ({0: torch.export.Dim("batch", min=1)},)
    program = torch.export.export(encoder, (rows(level, 2),), dynamic_shapes=free, strict=True)
    seven = rows(level, 7)
    torch.testing.assert_close(program.module()(seven), encoder(seven), rtol=1e-4, atol=1e-5)
