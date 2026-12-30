"""A network says when the sequence is too short for it, and not in its first step."""

import pytest

from neurophm.components import create
from neurophm.config import Choice, UserError
from neurophm.contracts.nn import Encoder


@pytest.mark.parametrize(("name", "size"), [("patch_transformer", "patch"), ("gru", "frame")])
def test_a_piece_has_to_fit_in_the_sequence(name: str, size: str) -> None:
    whole = create("networks", Choice(name=name, params={size: 64}), Encoder, inputs=1, length=64)
    assert whole.length == 64
    with pytest.raises(UserError, match=f"a {size} of 65 does not fit in a sequence of 64"):
        create("networks", Choice(name=name, params={size: 65}), Encoder, inputs=1, length=64)
