"""From a network of PyTorch to an ONNX file, which is only written if ONNX Runtime gives the same numbers."""

import logging
import warnings
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from typing import Protocol, cast

import numpy as np
import onnxruntime
import torch
from numpy.typing import NDArray
from onnx import ModelProto
from torch import Tensor, nn

from neurophm.files import replacing, sha256_of

_TRACED = 2  # rows of the batch with which the network is traced
_COMPARED = (1, 7, 64)  # and others: if the file had kept that size, it would fail with these

# On every export it says that torchvision is missing, and nothing here uses it
logging.getLogger("torch.onnx._internal.exporter._registration").setLevel(logging.ERROR)


class Session(Protocol):
    """What is used here of ONNX Runtime, which has no types."""

    def run(self, outputs: None, inputs: dict[str, NDArray[np.float32]]) -> Sequence[NDArray[np.float32]]: ...


def export(module: nn.Module, example: Tensor, path: Path, *, tolerance: float = 1e-4) -> str:
    """Writes ONNX with a free batch size and returns its SHA-256. It fails if ONNX Runtime gives other numbers.

    `module` is an encoder, alone or with its head, and `example` a batch of its input. The notes that the exporter
    leaves in the file are removed: they are a third of it when the encoder is small. `tolerance` is a share of the
    largest number that the network answers.
    """
    network = deepcopy(module).cpu().eval()  # the one received stays as it was, perhaps in the middle of its training
    example = example.detach().cpu()
    model = _trace(network, example)
    _compare(network, model, example, tolerance)
    with replacing(path) as file:
        file.write(model)
    return sha256_of(path)


@contextmanager
def _without_shortcuts() -> Generator[None]:
    """Without gradients, PyTorch works out each layer of a Transformer with an operation that ONNX does not have."""
    before = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        yield
    finally:
        torch.backends.mha.set_fastpath_enabled(before)


def _trace(network: nn.Module, example: Tensor) -> bytes:
    with torch.no_grad(), _without_shortcuts(), warnings.catch_warnings():
        # The recurrent cells keep their weights in a second list too, which changes while they are traced
        warnings.filterwarnings("ignore", r"The tensor attributes .*_flat_weights")
        program = torch.onnx.export(
            network,
            (example.new_zeros(_TRACED, *example.shape[1:]),),
            dynamo=True,
            input_names=["x"],
            output_names=["y"],
            dynamic_shapes=({0: torch.export.Dim("batch", min=1)},),
            verbose=False,
        )
    model = cast(torch.onnx.ONNXProgram, program).model_proto
    _forget_its_origin(model)
    return model.SerializeToString(deterministic=True)


def _forget_its_origin(model: ModelProto) -> None:
    """Every operation comes with the lines of code that led to it, and so with the paths of this computer."""
    del model.metadata_props[:]
    for graph in (model.graph, *model.functions):
        del graph.metadata_props[:]
        del graph.value_info[:]  # the shapes in between, which ONNX Runtime works out by itself
        graph.doc_string = ""
        for node in graph.node:
            del node.metadata_props[:]
            node.doc_string = ""


def _compare(network: nn.Module, model: bytes, example: Tensor, tolerance: float) -> None:
    session = cast(Session, onnxruntime.InferenceSession(model, providers=["CPUExecutionProvider"]))
    generator = torch.Generator().manual_seed(0)
    batches = [example, *(torch.randn(size, *example.shape[1:], generator=generator) for size in _COMPARED)]
    with torch.no_grad():
        expected = [network(x) for x in batches]
    largest = torch.cat(expected).abs().max().item()
    for x, y in zip(batches, expected, strict=True):
        apart = np.abs(session.run(None, {"x": x.numpy()})[0] - y.numpy()).max()
        if not apart <= tolerance * largest:  # also when it is not a number
            raise RuntimeError(
                f"with {len(x)} rows, ONNX Runtime is {apart:.1e} away from PyTorch, which answers up to {largest:.1e}"
            )
