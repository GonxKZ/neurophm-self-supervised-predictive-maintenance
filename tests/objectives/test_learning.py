"""Every objective learns something at both levels of the model, with the same code, and what it says it learns."""

import math
from dataclasses import replace

import pytest
import torch
from pydantic import JsonValue
from torch import Tensor, nn

from neurophm.components import available, create
from neurophm.config import Choice, UserError
from neurophm.contracts.nn import Batch, Encoder, Objective, Scoring
from neurophm.objectives.latent_forecast import LatentForecast, sigreg
from neurophm.objectives.masked_autoencoder import MaskedAutoencoder
from training.toys import NothingIsRead

LEVELS = pytest.mark.parametrize(("inputs", "length", "patch"), [(1, 2560, 128), (20, 16, 1)], ids=["record", "trend"])
EVERY = {name: Choice(name=name) for name in available("objectives")} | {
    "centred": Choice(name="latent_forecast", params={"centred": True}),
    "slow_copy": Choice(name="latent_forecast", params={"target": "slow_copy"}),
    "vicreg": Choice(name="latent_forecast", params={"regulariser": "vicreg"}),
}
DETECTORS = ("autoencoder", "variational_autoencoder", "latent_forecast", "centred", "slow_copy", "vicreg")


def make_batch(inputs: int, length: int, generator: torch.Generator) -> Batch:
    x = torch.randn(16, inputs, length, generator=generator)
    return Batch(
        x=x,
        bearing=torch.arange(16) % 4,
        bearings=4,
        y=0.7 * x + 0.3 * torch.randn(16, inputs, length, generator=generator),
        gap=6 * torch.rand(16, generator=generator),
        minute=30 * torch.rand(16, generator=generator),
        target=torch.arange(16) // 4 % 2,
        known=torch.arange(16) % 5 != 0,
    )


def make_method(choice: Choice, inputs: int = 1, length: int = 64, patch: int = 16) -> Objective:
    torch.manual_seed(0)
    network = Choice(name="patch_transformer", params={"patch": patch, "width": 16, "depth": 1})
    encoder = create("networks", network, Encoder, inputs=inputs, length=length)
    return create("objectives", choice, Objective, encoder=encoder)


def loss_of(method: Objective, batch: Batch) -> Tensor:
    """Always with the same random numbers, so that two losses can be compared."""
    return torch.stack(list(method.losses(batch, torch.Generator().manual_seed(7)).values())).sum()


@LEVELS
@pytest.mark.parametrize("name", EVERY)
def test_the_loss_goes_down_on_a_fixed_batch(inputs: int, length: int, patch: int, name: str) -> None:
    method = make_method(EVERY[name], inputs, length, patch)
    generator = torch.Generator().manual_seed(0)
    optimiser = torch.optim.AdamW([p for p in method.parameters() if p.requires_grad], 3e-3)
    fixed = make_batch(inputs, length, generator)
    before = loss_of(method, fixed).item()
    for step in range(10):
        total = torch.stack(list(method.losses(fixed, generator).values())).sum()
        optimiser.zero_grad()
        total.backward()
        optimiser.step()
        method.after_step(torch.tensor(step / 10))
    assert loss_of(method, fixed).item() < 0.98 * before


@LEVELS
@pytest.mark.parametrize("name", EVERY)
def test_no_objective_reads_the_value_of_a_tensor(inputs: int, length: int, patch: int, name: str) -> None:
    method = make_method(EVERY[name], inputs, length, patch)
    batch = make_batch(inputs, length, torch.Generator())
    with NothingIsRead():
        loss = loss_of(method, batch)
        loss.backward()
        method.after_step(torch.tensor(0.5))
        with pytest.raises(AssertionError, match="waits for the value"):
            loss.item()


@LEVELS
@pytest.mark.parametrize("name", DETECTORS)
def test_the_error_of_a_row_does_not_depend_on_the_others(inputs: int, length: int, patch: int, name: str) -> None:
    method = make_method(EVERY[name], inputs, length, patch)
    assert isinstance(method, Scoring)
    together = make_batch(inputs, length, torch.Generator().manual_seed(0))
    errors = method.errors(together)
    assert errors.shape == (16,)
    assert not errors.requires_grad
    assert (errors.sort().values.diff() > 0).all()  # each row has its own
    assert torch.equal(errors, method.errors(together))  # nothing in it is drawn at random
    assert together.y is not None
    assert together.gap is not None
    for row in (0, 9):
        alone = Batch(together.x[row : row + 1], together.bearing[row : row + 1], bearings=4)
        alone = replace(alone, y=together.y[row : row + 1], gap=together.gap[row : row + 1])
        torch.testing.assert_close(method.errors(alone), errors[row : row + 1], rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("name", ["autoencoder", "variational_autoencoder"])
def test_the_error_of_a_reconstruction_is_its_mean_square(name: str) -> None:
    method = make_method(EVERY[name])
    batch = make_batch(1, 64, torch.Generator().manual_seed(0))
    last = method.get_submodule("decoder")
    assert isinstance(last, nn.Sequential)
    for value in last[-1].parameters():
        nn.init.zeros_(value)  # it rebuilds zeros
    assert isinstance(method, Scoring)
    torch.testing.assert_close(method.errors(batch), batch.x.square().mean((1, 2)))
    terms = method.losses(batch, torch.Generator().manual_seed(0))
    torch.testing.assert_close(terms["reconstruction"], batch.x.square().mean())


def test_the_variational_autoencoder_only_draws_its_code_while_it_learns() -> None:
    method = make_method(EVERY["variational_autoencoder"])
    batch = make_batch(1, 64, torch.Generator().manual_seed(0))
    one, other = (method.losses(batch, torch.Generator().manual_seed(seed)) for seed in (0, 1))
    assert one["reconstruction"] != other["reconstruction"]
    assert one["divergence"] == other["divergence"]


def test_beta_weighs_the_divergence_against_the_sum_over_the_window() -> None:
    """The equation adds the squares of the whole window. Here both terms are divided by its number of values."""
    batch = make_batch(1, 64, torch.Generator().manual_seed(0))
    values = [
        make_method(Choice(name="variational_autoencoder", params={"beta": beta})).losses(
            batch, torch.Generator().manual_seed(0)
        )["divergence"]
        for beta in (1.0, 4.0)
    ]
    torch.testing.assert_close(values[1], 4 * values[0])
    method = make_method(EVERY["variational_autoencoder"])
    for part in method.get_submodule("describe").parameters():
        nn.init.ones_(part) if part.ndim == 1 else nn.init.zeros_(part)
    # Every code is N(1, e) in its 32 components, and each one adds (1 + e - 1 - 1) / 2
    value = method.losses(batch, torch.Generator().manual_seed(0))["divergence"].item()
    assert value == pytest.approx(32 * (math.e - 1) / 2 / 64)


def test_the_masked_autoencoder_rejects_an_encoder_without_patches() -> None:
    encoder = create("networks", Choice(name="gru"), Encoder, inputs=1, length=2560)
    with pytest.raises(UserError, match="works with patches"):
        create("objectives", Choice(name="masked_autoencoder"), Objective, encoder=encoder)


def test_the_decoder_rebuilds_the_patches_that_it_has_not_seen_and_no_others() -> None:
    """If it saw them, or if its error were that of the visible ones, the loss would go down all the same."""
    torch.manual_seed(0)
    network = Choice(name="patch_transformer", params={"patch": 4, "width": 16, "depth": 1})
    encoder = create("networks", network, Encoder, inputs=1, length=32)
    method = create("objectives", Choice(name="masked_autoencoder"), MaskedAutoencoder, encoder=encoder)
    rebuilt: list[Tensor] = []

    def keep(_layer: nn.Module, _given: object, made: Tensor) -> None:
        rebuilt.append(made)

    method.leave.register_forward_hook(keep)

    def loss(x: Tensor) -> float:
        batch = Batch(x, torch.zeros(1, dtype=torch.long), bearings=1)
        return method.losses(batch, torch.Generator().manual_seed(0))["reconstruction"].item()

    def seen(patch: int) -> bool:
        """Whether changing it changes what is rebuilt."""
        other = x.clone()
        other[..., 4 * patch : 4 * patch + 4] += torch.randn(4)
        loss(x)
        loss(other)
        return not torch.equal(rebuilt[-1], rebuilt[-2])

    x = (2 ** (torch.arange(8) / 2)).repeat_interleave(4)[None, None]  # the square of patch number p is 2 ** p
    shown = {patch for patch in range(8) if seen(patch)}
    assert len(shown) == 2

    nn.init.zeros_(method.leave.weight)
    nn.init.zeros_(method.leave.bias)
    squares = round(6 * loss(x))  # it rebuilds zeros, so this is the sum of the squares of the patches that count
    assert {patch for patch in range(8) if squares >> patch & 1} == set(range(8)) - shown


def test_the_decoder_knows_which_patch_it_is_rebuilding() -> None:
    """Otherwise it could only answer the same for all of them."""
    method = make_method(EVERY["masked_autoencoder"], length=32, patch=4)
    rebuilt: list[Tensor] = []

    def keep(_layer: nn.Module, _given: object, made: Tensor) -> None:
        rebuilt.append(made)

    method.get_submodule("leave").register_forward_hook(keep)
    loss_of(method, make_batch(1, 32, torch.Generator().manual_seed(0)))
    assert rebuilt[0].shape == (16, 6, 4)
    for row in rebuilt[0]:
        assert (torch.cdist(row, row) + torch.eye(6) > 1e-3).all()


def test_no_layer_of_the_decoder_starts_as_a_copy_of_another() -> None:
    """`nn.TransformerEncoder` would repeat the one that it receives, with its weights."""
    decoder = make_method(EVERY["masked_autoencoder"]).get_submodule("decoder")
    one, other = (layer for layer in decoder.modules() if isinstance(layer, nn.TransformerEncoderLayer))
    matrices = [(p, q) for p, q in zip(one.parameters(), other.parameters(), strict=True) if p.ndim == 2]
    assert len(matrices) == 4  # two of the attention and two after it
    assert not any(torch.equal(p, q) for p, q in matrices)


@pytest.mark.parametrize(("patch", "hidden"), [(256, 0.01), (256, 0.04), (2560, 0.7)])
def test_the_masked_autoencoder_has_to_hide_something(patch: int, hidden: float) -> None:
    network = Choice(name="patch_transformer", params={"patch": patch, "width": 16, "depth": 1})
    encoder = create("networks", network, Encoder, inputs=1, length=2560)
    choice = Choice(name="masked_autoencoder", params={"hidden": hidden})
    with pytest.raises(UserError, match=f"hiding {hidden} of {2560 // patch} patches leaves nothing to rebuild"):
        create("objectives", choice, Objective, encoder=encoder)


@pytest.mark.parametrize("name", ["latent_forecast", "slow_copy", "vicreg"])
def test_the_forecast_depends_on_how_far_ahead_it_looks(name: str) -> None:
    method = make_method(EVERY[name])
    batch = make_batch(1, 64, torch.Generator().manual_seed(0))
    soon, late = (replace(batch, gap=torch.full((16,), octaves)) for octaves in (0.0, 6.0))
    forecasts = [method.losses(b, torch.Generator().manual_seed(0))["forecast"].item() for b in (soon, late)]
    assert forecasts[0] != forecasts[1]
    assert isinstance(method, Scoring)
    assert not torch.equal(method.errors(soon), method.errors(late))


def test_sigreg_is_the_integral_of_its_equation() -> None:
    """With the weight exp(-t^2 / 2), these two are sums of Gaussian integrals and can be done by hand."""
    generator = torch.Generator().manual_seed(0)
    collapsed = 256 * math.sqrt(2 * math.pi) * (1 - math.sqrt(2) + 1 / math.sqrt(3))
    assert sigreg(torch.zeros(256, 8), 16, generator).item() == pytest.approx(collapsed, rel=1e-3)
    normal = math.sqrt(2 * math.pi) * (1 - 1 / math.sqrt(3))  # 1.06, whatever the size of the batch
    values = [sigreg(torch.randn(256, 8, generator=generator), 64, generator).item() for _ in range(50)]
    assert sum(values) / 50 == pytest.approx(normal, rel=0.1)


@pytest.mark.parametrize("name", ["latent_forecast", "centred", "vicreg"])
def test_a_collapsed_representation_pays_and_the_slow_copy_does_not_notice(name: str) -> None:
    """If every row gets the same vector, the forecast is perfect: only the second term says that nothing is learnt."""
    terms: dict[str, dict[str, float]] = {}
    for key in (name, "slow_copy"):
        method = make_method(EVERY[key])
        assert isinstance(method, LatentForecast)
        for head in (method.project, method.predict, *([method.slow[1]] if method.slow is not None else [])):
            for value in head.parameters():
                nn.init.zeros_(value)
        batch = make_batch(1, 64, torch.Generator().manual_seed(0))
        terms[key] = {k: v.item() for k, v in method.losses(batch, torch.Generator().manual_seed(0)).items()}
    assert terms["slow_copy"] == {"forecast": 0}
    assert terms[name]["forecast"] == 0
    # What each regulariser gives to 16 equal vectors
    collapse = 0.05 * 16 * math.sqrt(2 * math.pi) * (1 - math.sqrt(2) + 1 / math.sqrt(3))
    assert terms[name]["spread"] == pytest.approx(2 * 25 * 0.99 if name == "vicreg" else collapse, rel=1e-3)


class Raw(Encoder):
    """The input itself."""

    def __init__(self) -> None:
        super().__init__()
        self.inputs, self.length, self.width = 1, 64, 64

    def forward(self, x: Tensor) -> Tensor:
        return x[:, 0]


def spread_of(x: Tensor, y: Tensor, bearing: Tensor, **params: JsonValue) -> float:
    """The second term, when the representations of the two sides are `x` and `y`."""
    method = create("objectives", Choice(name="latent_forecast", params=params), LatentForecast, encoder=Raw())
    method.project = nn.Sequential()
    batch = Batch(x[:, None], bearing, bearings=8, y=y[:, None], gap=torch.zeros(len(x)))
    return method.losses(batch, torch.Generator().manual_seed(0))["spread"].item()


def test_the_regulariser_looks_at_both_sides_and_is_weighed() -> None:
    generator = torch.Generator().manual_seed(0)
    normal, nothing = torch.randn(256, 64, generator=generator), torch.zeros(256, 64)
    bearing = torch.arange(256) % 8
    collapse = 256 * math.sqrt(2 * math.pi) * (1 - math.sqrt(2) + 1 / math.sqrt(3))
    for x, y in ((normal, nothing), (nothing, normal)):
        assert spread_of(x, y, bearing) == pytest.approx(0.05 * collapse / 2, rel=0.03)  # the normal one adds 1 to 105
        assert spread_of(x, y, bearing, weight=0.4) == pytest.approx(0.4 * collapse / 2, rel=0.03)
        assert spread_of(x, y, bearing, regulariser="vicreg") == pytest.approx(25 * 0.99, rel=0.15)
    assert spread_of(nothing, nothing, bearing) == pytest.approx(0.05 * collapse, rel=1e-3)


def test_what_the_regulariser_does_not_weigh_is_left_for_the_forecast() -> None:
    batch = make_batch(1, 64, torch.Generator().manual_seed(0))
    settings: list[dict[str, JsonValue]] = [{"weight": 0.0}, {"weight": 0.5}, {"regulariser": "vicreg"}]
    alone, half, vicreg = (
        make_method(Choice(name="latent_forecast", params=params)).losses(batch, torch.Generator().manual_seed(0))
        for params in settings
    )
    torch.testing.assert_close(half["forecast"], alone["forecast"] / 2)
    torch.testing.assert_close(vicreg["forecast"], 25 * alone["forecast"])


def test_only_the_centred_variant_sees_that_the_code_is_the_name_of_the_bearing() -> None:
    generator = torch.Generator().manual_seed(0)
    bearing = torch.arange(256) % 8
    name = torch.randn(8, 64, generator=generator)[bearing]
    name = name / name.std(0)
    collapse = 0.05 * 256 * math.sqrt(2 * math.pi) * (1 - math.sqrt(2) + 1 / math.sqrt(3))
    assert spread_of(name, name, bearing, centred=True) == pytest.approx(collapse, rel=1e-3)
    assert spread_of(name, name, bearing) < 0.6 * collapse


@pytest.mark.parametrize("params", [{"centred": True}, {"regulariser": "vicreg"}])
def test_the_slow_copy_has_nothing_to_regularise(params: dict[str, bool | str]) -> None:
    with pytest.raises(UserError, match="slow_copy does not use a regulariser"):
        make_method(Choice(name="latent_forecast", params={"target": "slow_copy", **params}))


def test_the_target_of_the_slow_copy_receives_no_gradient() -> None:
    batch = make_batch(1, 64, torch.Generator().manual_seed(0))
    assert batch.y is not None
    for name, learns in (("slow_copy", False), ("latent_forecast", True)):
        method = make_method(EVERY[name])
        later = batch.y.clone().requires_grad_()
        loss_of(method, replace(batch, y=later)).backward()
        assert (later.grad is not None) is learns, name
    method = make_method(EVERY["slow_copy"])
    loss_of(method, batch).backward()
    assert isinstance(method, LatentForecast)
    assert method.slow is not None
    assert all(p.grad is None and not p.requires_grad for p in method.slow.parameters())
    assert all(p.grad is not None for p in method.encoder.parameters())


def test_the_vectors_of_the_slow_copy_always_have_the_same_size() -> None:
    """Nothing else stops it from growing or vanishing with the encoder that it follows."""
    method = make_method(EVERY["slow_copy"])
    assert isinstance(method, LatentForecast)
    for value in method.predict.parameters():
        nn.init.zeros_(value)
    batch = make_batch(1, 64, torch.Generator().manual_seed(0))
    errors = method.errors(batch)  # from zero to vectors with a mean square of one
    torch.testing.assert_close(errors, torch.ones(16), atol=0.01, rtol=0)


def test_the_slow_copy_only_moves_towards_the_encoder() -> None:
    method = make_method(Choice(name="latent_forecast", params={"target": "slow_copy", "momentum": 0.5}))
    encoder = method.encoder
    slow = [p for p in method.parameters() if not p.requires_grad]
    before = [p.clone() for p in slow]
    method.after_step(torch.tensor(0.0))
    assert all(torch.equal(a, b) for a, b in zip(slow, before, strict=True)), "the copy starts equal, so it stays"
    with torch.no_grad():
        for p in encoder.parameters():
            p.add_(1.0)
    method.after_step(torch.tensor(0.0))  # at the start it moves by 1 - momentum
    copied = slow[: len(list(encoder.parameters()))]
    for now, old in zip(copied, before, strict=False):
        torch.testing.assert_close(now, old + 0.5)
    method.after_step(torch.tensor(1 / 3))  # later, by (1 - momentum) * (1 + cos(pi / 3)) / 2
    for now, old in zip(copied, before, strict=False):
        torch.testing.assert_close(now, old + 0.5 + 0.375 * 0.5)
    method.after_step(torch.tensor(1.0))  # and at the end it stops
    for now, old in zip(copied, before, strict=False):
        torch.testing.assert_close(now, old + 0.6875)
