"""What masked modelling hides, and that neither of the two maskers can see it."""

import pytest
import torch
from torch import Tensor, nn

from neurophm.components import create
from neurophm.config import Choice, UserError
from neurophm.contracts.nn import Batch, Encoder, Objective
from neurophm.objectives.masked_autoencoder import MaskedAutoencoder
from neurophm.objectives.masked_modelling import MaskedModelling, Params, spans


def runs(hidden: Tensor) -> Tensor:
    """The length of every run of hidden patches in one row."""
    edges = torch.diff(hidden.int(), prepend=torch.zeros(1).int(), append=torch.zeros(1).int())
    return torch.nonzero(edges == -1)[:, 0] - torch.nonzero(edges == 1)[:, 0]


def test_masked_modelling_hides_15_percent_in_spans_of_3_patches() -> None:
    hidden = spans(1, 400_000, Params(), torch.Generator().manual_seed(0))[0]
    assert hidden.float().mean().item() == pytest.approx(0.15, rel=0.03)
    lengths = runs(hidden).float()
    assert lengths.mean().item() == pytest.approx(3, rel=0.03)
    # Geometric lengths: each run goes on with the same probability, whatever it has already lasted
    assert (lengths == 1).float().mean().item() == pytest.approx(1 / 3, rel=0.03)
    assert (lengths[lengths > 5] == 6).float().mean().item() == pytest.approx(1 / 3, rel=0.1)


def test_every_patch_is_hidden_as_often_also_the_first_and_the_last() -> None:
    hidden = spans(100_000, 16, Params(), torch.Generator().manual_seed(0))
    torch.testing.assert_close(hidden.float().mean(0), torch.full((16,), 0.15), atol=0.006, rtol=0)


@pytest.mark.parametrize(("hidden", "span"), [(0.5, 2.0), (0.3, 1.5), (0.6, 5.0)])
def test_another_share_and_another_span_are_respected(hidden: float, span: float) -> None:
    params = Params(hidden=hidden, span=span)
    found = spans(1, 400_000, params, torch.Generator().manual_seed(0))[0]
    assert found.float().mean().item() == pytest.approx(hidden, rel=0.03)
    assert runs(found).float().mean().item() == pytest.approx(span, rel=0.03)


def test_a_span_that_is_too_short_for_that_share_is_rejected() -> None:
    """Hiding 80 % at random already leaves runs of five patches."""
    encoder = make_encoder()
    with pytest.raises(UserError, match=r"hiding 0\.8 of the patches leaves spans of at least 5 of them"):
        create(
            "objectives", Choice(name="masked_modelling", params={"hidden": 0.8, "span": 4}), Objective, encoder=encoder
        )


def make_encoder(patch: int = 4) -> Encoder:
    torch.manual_seed(0)
    network = Choice(name="patch_transformer", params={"patch": patch, "width": 16, "depth": 1})
    return create("networks", network, Encoder, inputs=1, length=32)


def code_of(method: Objective, leave: nn.Module, x: Tensor) -> Tensor:
    """What the encoder gives to the module that comes after it, with the same patches hidden every time."""
    kept: list[Tensor] = []

    def keep(_layer: nn.Module, given: tuple[Tensor, ...]) -> None:
        kept.append(given[0].detach())

    handle = leave.register_forward_pre_hook(keep)
    method.losses(Batch(x, torch.zeros(len(x), dtype=torch.long), bearings=1), torch.Generator().manual_seed(3))
    handle.remove()
    return kept[0]


@pytest.mark.parametrize("name", ["masked_autoencoder", "masked_modelling"])
def test_what_is_hidden_does_not_reach_the_code(name: str) -> None:
    params = {"hidden": 0.5} if name == "masked_modelling" else {}
    method = create("objectives", Choice(name=name, params=dict(params)), Objective, encoder=make_encoder())
    leave = method.enter if isinstance(method, MaskedAutoencoder) else method.get_submodule("leave")
    x = torch.randn(1, 1, 32, generator=torch.Generator().manual_seed(0))
    code = code_of(method, leave, x)

    def seen(patch: int) -> bool:
        other = x.clone()
        other[..., 4 * patch : 4 * patch + 4] += 1
        return not torch.equal(code_of(method, leave, other), code)

    shown = {patch for patch in range(8) if seen(patch)}
    if isinstance(method, MaskedModelling):
        hidden = spans(1, 8, method.params, torch.Generator().manual_seed(3))[0]
        assert shown == {patch for patch in range(8) if not hidden[patch]}
        assert 0 < len(shown) < 8
        assert code.shape == (1, 8, 16)  # it still has a place for every patch
    else:
        assert len(shown) == 2
        assert code.shape == (1, 2, 16)


def test_the_error_of_masked_modelling_is_that_of_what_is_hidden() -> None:
    method = create("objectives", Choice(name="masked_modelling"), MaskedModelling, encoder=make_encoder())
    nn.init.zeros_(method.leave.weight)
    nn.init.zeros_(method.leave.bias)
    x = torch.randn(16, 1, 32, generator=torch.Generator().manual_seed(0))
    batch = Batch(x, torch.zeros(16, dtype=torch.long), bearings=1)
    hidden = spans(16, 8, method.params, torch.Generator().manual_seed(3))
    squares = x.reshape(16, 8, 4).square().mean(2)  # it rebuilds zeros
    loss = method.losses(batch, torch.Generator().manual_seed(3))["reconstruction"]
    assert loss.item() == pytest.approx(squares[hidden].mean().item())


def test_masked_modelling_needs_an_encoder_with_patches() -> None:
    encoder = create("networks", Choice(name="gru"), Encoder, inputs=1, length=2560)
    with pytest.raises(UserError, match="masked modelling needs an encoder that works with patches"):
        create("objectives", Choice(name="masked_modelling"), Objective, encoder=encoder)
