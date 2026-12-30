"""Masked autoencoder: the encoder sees a few patches and a small decoder rebuilds the rest (arXiv:2111.06377)."""

from typing import Annotated

import torch
from pydantic import Field
from torch import Tensor, nn
from torch.nn import functional as F

from neurophm.config import Strict, UserError
from neurophm.contracts.nn import Batch, Encoder, Objective, TokenEncoder


class Params(Strict):
    hidden: Annotated[float, Field(gt=0, lt=1)] = 0.7
    decoder_width: Annotated[int, Field(ge=8, multiple_of=4)] = 64  # shared by four heads
    decoder_depth: Annotated[int, Field(ge=1)] = 2


class MaskedAutoencoder(Objective):
    def __init__(self, params: Params, encoder: TokenEncoder) -> None:
        super().__init__()
        self.encoder, self.tokens = encoder, encoder
        self.visible = max(1, round(encoder.tokens * (1 - params.hidden)))
        size = params.decoder_width
        self.enter = nn.Linear(encoder.width, size)
        self.gap = nn.Parameter(torch.zeros(size))
        self.positions = nn.Parameter(0.02 * torch.randn(encoder.tokens, size))
        layers = [  # `nn.TransformerEncoder` would copy a single one, with its weights
            nn.TransformerEncoderLayer(size, 4, 4 * size, 0.0, "gelu", batch_first=True, norm_first=True)
            for _ in range(params.decoder_depth)
        ]
        self.decoder = nn.Sequential(*layers)
        self.leave = nn.Linear(size, encoder.inputs * encoder.patch)

    def losses(self, batch: Batch, generator: torch.Generator) -> dict[str, Tensor]:
        net = self.tokens
        patches = net.patches(batch.x)
        rows = len(patches)
        order = torch.rand(rows, net.tokens, device=patches.device, generator=generator).argsort(1)
        shown, hidden = order[:, : self.visible], order[:, self.visible :]
        tokens = net.embed(patches) + net.positions
        code = net.encode(tokens.gather(1, shown[..., None].expand(-1, -1, net.width)))
        known = self.enter(code) + self.positions[shown]
        filled = self.decoder(torch.cat([known, self.gap + self.positions[hidden]], 1))[:, self.visible :]
        goal = patches.gather(1, hidden[..., None].expand(-1, -1, patches.shape[2]))
        return {"reconstruction": F.mse_loss(self.leave(filled).float(), goal.float())}


def build(params: Params, encoder: Encoder) -> Objective:
    if not isinstance(encoder, TokenEncoder):
        raise UserError("the masked autoencoder needs an encoder that works with patches")
    built = MaskedAutoencoder(params, encoder)
    if built.visible == encoder.tokens:
        raise UserError(f"hiding {params.hidden} of {encoder.tokens} patches leaves nothing to rebuild")
    return built
