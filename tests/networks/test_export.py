"""The ONNX file gives the numbers of the network, or there is no file."""

import hashlib
from pathlib import Path
from typing import cast

import onnx
import onnxruntime
import pytest
import torch
from torch import Tensor, nn

from networks.levels import LEVELS, NETWORKS, RECORD, TREND, Level
from neurophm.networks._export import Session, export

SMALL = {"width": 16, "depth": 1}


def answers(path: Path, x: Tensor) -> Tensor:
    session = cast(Session, onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"]))
    return torch.from_numpy(session.run(None, {"x": x.numpy()})[0])


@pytest.mark.parametrize("level", LEVELS, ids=lambda level: level.name)
@pytest.mark.parametrize("name", NETWORKS)
def test_the_file_answers_like_the_network(level: Level, name: str, tmp_path: Path) -> None:
    torch.manual_seed(0)
    encoder = level.build(name)
    path = tmp_path / "encoder.onnx"
    fingerprint = export(encoder, torch.randn(3, level.inputs, level.length), path)
    assert fingerprint == hashlib.sha256(path.read_bytes()).hexdigest()
    assert encoder.training  # its training can go on
    encoder.eval()
    for size in (1, 7, 64):
        x = torch.randn(size, level.inputs, level.length)
        with torch.no_grad():
            expected = encoder(x)
        assert (answers(path, x) - expected).abs().max() < 1e-4 * expected.abs().max()


def test_a_frozen_encoder_goes_with_its_head_in_one_file(tmp_path: Path) -> None:
    """PyTorch works out a frozen Transformer with an operation of its own, that ONNX does not have."""
    encoder = TREND.build("patch_transformer", **SMALL).requires_grad_(False)
    whole = nn.Sequential(encoder, nn.Linear(encoder.width, 3))
    x = torch.randn(5, TREND.inputs, TREND.length)
    export(whole, x, tmp_path / "whole.onnx")
    assert not any(p.requires_grad for p in encoder.parameters())
    torch.testing.assert_close(answers(tmp_path / "whole.onnx", x), whole.eval()(x).detach(), atol=1e-5, rtol=1e-4)


class Altered(nn.Module):
    """Gives one number to PyTorch and another one to the file."""

    def __init__(self, encoder: nn.Module, factor: float) -> None:
        super().__init__()
        self.encoder, self.factor = encoder, factor

    def forward(self, x: Tensor) -> Tensor:
        return self.encoder(x) * (self.factor if torch.compiler.is_exporting() else 1)


class Drawn(nn.Module):
    """What a variational autoencoder does by mistake if it goes on drawing its code once it is trained."""

    def forward(self, x: Tensor) -> Tensor:
        return x + 0.01 * torch.randn_like(x)


def test_an_altered_network_is_not_delivered(tmp_path: Path) -> None:
    encoder, example = TREND.build("patch_transformer", **SMALL), torch.randn(2, TREND.inputs, TREND.length)
    path = tmp_path / "encoder.onnx"
    path.write_bytes(b"the one that was there")
    broken = TREND.build("patch_transformer", **SMALL)
    nn.init.constant_(broken.get_parameter("projection.weight"), torch.nan)
    for network in (Altered(encoder, 1.001), nn.Sequential(encoder, Drawn()), broken):
        with pytest.raises(RuntimeError, match="away from PyTorch"):
            export(network, example, path)
    assert [file.name for file in tmp_path.iterdir()] == ["encoder.onnx"]
    assert path.read_bytes() == b"the one that was there"
    export(Altered(encoder, 1.001), example, path, tolerance=0.01)


def test_the_file_keeps_no_notes_and_fits_in_the_repository(tmp_path: Path) -> None:
    """The notes say where each operation comes from, with the paths of the computer that exported it."""
    encoder = RECORD.build("patch_transformer", width=64)  # the size of the model of the demo
    example = torch.randn(2, RECORD.inputs, RECORD.length)
    path = tmp_path / "encoder.onnx"
    fingerprint = export(encoder, example, path)
    assert path.stat().st_size < 1024 * 1024
    assert b"site-packages" not in path.read_bytes()
    graph = onnx.load(path).graph
    assert not any(node.metadata_props or node.doc_string for node in graph.node)
    assert not graph.value_info
    assert export(encoder, example, tmp_path / "again.onnx") == fingerprint
