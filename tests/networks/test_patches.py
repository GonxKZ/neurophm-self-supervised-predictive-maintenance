"""What the masked objectives ask of the only network that can hide a part of its input."""

import pytest
import torch
from torch import Tensor

from networks.levels import LEVELS, RECORD, Level
from neurophm.contracts.nn import TokenEncoder

both_levels = pytest.mark.parametrize("level", LEVELS, ids=lambda level: level.name)


def network(level: Level) -> tuple[TokenEncoder, Tensor]:
    """The network and the patches of three rows, embedded and still without their position."""
    torch.manual_seed(0)
    encoder = level.build("patch_transformer")
    assert isinstance(encoder, TokenEncoder)
    return encoder, encoder.embed(encoder.patches(torch.randn(3, level.inputs, level.length)))


@both_levels
def test_the_order_of_the_patches_is_only_in_their_positions(level: Level) -> None:
    encoder, patches = network(level)
    order = torch.randperm(encoder.tokens)
    encoded = encoder.encode(patches + encoder.positions)
    with_their_position = encoder.encode((patches + encoder.positions)[:, order])
    torch.testing.assert_close(with_their_position, encoded[:, order], rtol=1e-4, atol=1e-5)
    with_another = encoder.encode(patches[:, order] + encoder.positions)
    assert (with_another - encoded[:, order]).abs().max() > 0.01


@both_levels
def test_it_encodes_any_number_of_patches(level: Level) -> None:
    encoder, patches = network(level)
    longer = torch.cat([patches + encoder.positions] * 2, 1)
    for count in (1, 3, encoder.tokens, 2 * encoder.tokens):
        assert encoder.encode(longer[:, :count]).shape == (3, count, encoder.width)


def test_each_layer_starts_with_weights_of_its_own() -> None:
    """The class of PyTorch that stacks these layers copies one of them, and all start with the same weights."""
    encoder, _ = network(RECORD)
    attention = [p for name, p in encoder.named_parameters() if name.endswith("in_proj_weight")]
    assert len(attention) == 4
    assert not any(torch.equal(attention[0], other) for other in attention[1:])
