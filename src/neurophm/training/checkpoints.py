"""What is kept of a training: the state that lets it go on, and the encoder that comes out of it.

<folder>/training.pt           everything that the next step depends on; it is deleted when the training ends
<folder>/encoder.safetensors   the weights of an encoder
<folder>/encoder.json          the network that rebuilds it and the bearings that it has seen
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Literal

import torch
from pydantic import Field
from safetensors.torch import load, save

from neurophm.components import create, resolve
from neurophm.config import Choice, Strict, UserError, explaining, read_json
from neurophm.contracts.nn import Encoder
from neurophm.contracts.runs import Sha256
from neurophm.files import replacing, sha256_of
from neurophm.training.step import Trainer

_WEIGHTS, _CARD = "encoder.safetensors", "encoder.json"


class EncoderCard(Strict):
    """encoder.json."""

    schema_version: Literal[1] = 1
    network: Choice  # with every default, so that changing one does not change the encoders of before
    inputs: Annotated[int, Field(ge=1)]
    length: Annotated[int, Field(ge=1)]
    seen: tuple[str, ...]  # the bearings that trained it, with or without their label, and their trials
    sha256: Sha256  # of the weights


def save_training(trainer: Trainer, path: Path) -> None:
    with replacing(path) as file:
        torch.save(trainer.state(), file)


def load_training(trainer: Trainer, path: Path) -> None:
    """Goes on from a checkpoint of the same training: same plan, same seed and same networks."""
    state = torch.load(path, map_location=trainer.device, weights_only=True)
    for name, value in (("plan", trainer.plan.model_dump()), ("seed", trainer.generator.initial_seed())):
        if state[name] != value:
            raise UserError(f"{path} belongs to a training with another {name}; delete it to begin again")
    trainer.restore(state)


def save_encoder(encoder: Encoder, network: Choice, seen: Sequence[str], folder: Path) -> str:
    """The weights, the network that rebuilds them and the bearings they have seen, never with pickle.

    Returns the SHA-256 of `encoder.safetensors`.
    """
    weights = folder / _WEIGHTS
    with replacing(weights) as file:
        file.write(save({name: value.detach().cpu().contiguous() for name, value in encoder.state_dict().items()}))
    card = EncoderCard(
        network=resolve("networks", network),
        inputs=encoder.inputs,
        length=encoder.length,
        seen=tuple(sorted(set(seen))),
        sha256=sha256_of(weights),
    )
    with replacing(folder / _CARD) as file:
        file.write(card.model_dump_json(indent=2).encode())
    return card.sha256


def load_encoder(folder: Path, *, unseen: Sequence[str]) -> Encoder:
    """Fails if the encoder has seen one of `unseen`, even without its label: the bearings that score or calibrate."""
    card = read_json(folder / _CARD, EncoderCard)
    leaked = sorted(set(card.seen).intersection(unseen))
    if leaked:
        raise UserError(f"the encoder of {folder} was trained with {', '.join(leaked)}, which it must not have seen")
    path = folder / _WEIGHTS
    with explaining(path):
        content = path.read_bytes()
        if sha256_of(path) != card.sha256:
            raise UserError("it is not the file that was saved")
    encoder = create("networks", card.network, Encoder, inputs=card.inputs, length=card.length)
    encoder.load_state_dict(load(content))
    return encoder.eval()
