"""A network says when a size of its configuration is wrong, and not in its first step."""

import pytest
import torch
from pydantic import JsonValue, ValidationError
from torch.nn import functional as F

from neurophm.components import create
from neurophm.config import Choice, UserError
from neurophm.contracts.nn import Encoder
from neurophm.networks._parts import Filter


def build(name: str, **params: JsonValue) -> Encoder:
    return create("networks", Choice(name=name, params=params), Encoder, inputs=1, length=64)


@pytest.mark.parametrize(
    ("name", "size"), [("gru", "frame"), ("lstm", "frame"), ("patch_transformer", "patch"), ("tcn", "frame")]
)
def test_the_pieces_have_to_fill_the_sequence(name: str, size: str) -> None:
    for whole in (1, 64):
        assert build(name, **{size: whole}).length == 64
    with pytest.raises(UserError, match=f"a {size} of 65 does not fit in a sequence of 64"):
        build(name, **{size: 65})
    with pytest.raises(UserError, match=f"a {size} of 24 leaves out the last 16 of a sequence of 64"):
        build(name, **{size: 24})


@pytest.mark.parametrize("name", ["cnn1d", "resnet1d"])
def test_the_filters_have_to_reach_the_end(name: str) -> None:
    assert build(name, first={"kernel": 63, "stride": 32}).length == 64
    with pytest.raises(UserError, match="a kernel of 65 does not fit in a sequence of 64"):
        build(name, first={"kernel": 65, "stride": 8})
    with pytest.raises(UserError, match=f"networks/{name}: first: .*a kernel of 8 has no centre"):
        build(name, first={"kernel": 8, "stride": 2})
    with pytest.raises(UserError, match=f"networks/{name}: rest: .*a stride of 5 would skip the end"):
        build(name, rest={"kernel": 7, "stride": 5})


def accepted(kernel: int, stride: int) -> bool:
    try:
        Filter(kernel=kernel, stride=stride)
    except ValidationError:
        return False
    return True


def reads_all(kernel: int, stride: int, length: int) -> bool:
    x = torch.zeros(1, 1, length, requires_grad=True)
    F.conv1d(x, torch.ones(1, 1, kernel), stride=stride, padding=kernel // 2).sum().backward()
    assert x.grad is not None
    return bool((x.grad > 0).all())


def test_a_stride_is_rejected_only_if_some_sequence_would_lose_its_end() -> None:
    for kernel in range(1, 12, 2):
        for stride in range(1, kernel + 2):
            lengths = range(kernel, kernel + 2 * stride)
            assert accepted(kernel, stride) == all(reads_all(kernel, stride, length) for length in lengths)
