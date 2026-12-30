"""An encoder on disk: the same vectors in another process, and a list of what it must not be asked about."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from torch import Tensor

from neurophm.components import create
from neurophm.config import Choice, UserError
from neurophm.contracts.nn import Encoder
from neurophm.files import sha256_of
from neurophm.training.checkpoints import load_encoder, save_encoder
from training.toys import SMALL

SEEN = ["ims/1", "ims/1-1", "femto/1_1"]


def make_encoder(network: Choice = SMALL, seed: int = 0) -> Encoder:
    torch.manual_seed(seed)
    return create("networks", network, Encoder, inputs=1, length=64)


def signals() -> Tensor:
    return torch.randn(5, 1, 64, generator=torch.Generator().manual_seed(0))


ANOTHER_PROCESS = """
import sys
from pathlib import Path
import torch
from neurophm.training.checkpoints import load_encoder
folder = Path(sys.argv[1])
with torch.no_grad():
    vectors = load_encoder(folder, unseen=["xjtu-sy/1_1"])(torch.load(folder / "signals.pt"))
torch.save(vectors, folder / "vectors.pt")
"""


@pytest.mark.parametrize("network", [SMALL, Choice(name="gru")], ids=lambda choice: choice.name)
def test_another_process_gets_the_same_vectors(network: Choice, tmp_path: Path) -> None:
    encoder = make_encoder(network).eval()
    save_encoder(encoder, network, SEEN, tmp_path)
    torch.save(signals(), tmp_path / "signals.pt")
    subprocess.run([sys.executable, "-c", ANOTHER_PROCESS, str(tmp_path)], check=True)
    with torch.no_grad():
        assert torch.equal(torch.load(tmp_path / "vectors.pt"), encoder(signals()))


@pytest.mark.parametrize("asked", ["femto/1_1", "ims/1", "ims/1-1"])
def test_an_encoder_is_not_measured_on_what_it_has_seen(asked: str, tmp_path: Path) -> None:
    save_encoder(make_encoder(), SMALL, SEEN, tmp_path)
    with pytest.raises(UserError, match=f"was trained with {asked}, which it must not have seen"):
        load_encoder(tmp_path, unseen=["xjtu-sy/1_1", asked])
    load_encoder(tmp_path, unseen=["xjtu-sy/1_1", "ims/3"])


def test_the_card_has_what_rebuilds_the_encoder_and_nothing_uses_pickle(tmp_path: Path) -> None:
    returned = save_encoder(make_encoder(), SMALL, ["femto/1_1", "ims/1-1", "femto/1_1"], tmp_path)
    assert {path.name for path in tmp_path.iterdir()} == {"encoder.json", "encoder.safetensors"}
    assert returned == sha256_of(tmp_path / "encoder.safetensors")
    assert json.loads((tmp_path / "encoder.json").read_text()) == {
        "schema_version": 1,
        "network": {
            "name": "patch_transformer",
            "params": {"patch": 8, "width": 16, "depth": 1, "heads": 4, "activation": "gelu"},
        },
        "inputs": 1,
        "length": 64,
        "seen": ["femto/1_1", "ims/1-1"],
        "sha256": returned,
    }


def test_the_same_weights_always_have_the_same_fingerprint(tmp_path: Path) -> None:
    one, same, other = (
        save_encoder(make_encoder(seed=seed), SMALL, SEEN, tmp_path / name)
        for name, seed in (("one", 0), ("same", 0), ("other", 1))
    )
    assert one == same != other


def test_weights_that_are_not_those_that_were_saved_are_rejected(tmp_path: Path) -> None:
    save_encoder(make_encoder(seed=0), SMALL, SEEN, tmp_path / "one")
    save_encoder(make_encoder(seed=1), SMALL, SEEN, tmp_path / "other")
    path = tmp_path / "one" / "encoder.safetensors"
    path.write_bytes((tmp_path / "other" / "encoder.safetensors").read_bytes())
    with pytest.raises(UserError, match=r"encoder\.safetensors: it is not the file that was saved"):
        load_encoder(tmp_path / "one", unseen=[])
    path.unlink()
    with pytest.raises(UserError, match=r"encoder\.safetensors does not exist"):
        load_encoder(tmp_path / "one", unseen=[])
    with pytest.raises(UserError, match=r"encoder\.json does not exist"):
        load_encoder(tmp_path / "nothing", unseen=[])
