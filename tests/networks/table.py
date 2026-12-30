"""Writes the table of docs/redes.md again, with what the networks are now.

PYTHONPATH=tests uv run --no-sync python -m networks.table
"""

from pathlib import Path

import torch
from pydantic import JsonValue
from torch import Tensor

from networks.levels import LEVELS, NETWORKS, Level
from neurophm.contracts.nn import Encoder, TokenEncoder
from neurophm.networks._parts import Averaged

DOCUMENT = Path(__file__).parents[2] / "docs" / "redes.md"
START, END = "<!-- written by tests/networks/table.py -->\n", "<!-- until here -->\n"
PLAIN: dict[str, dict[str, JsonValue]] = {name: {"normalise": False} for name in ("cnn1d", "resnet1d")}
HEAD = (
    "| Red | Parámetros, registro | Alcance, muestras | Parámetros, tendencia | Alcance, filas |\n"
    "|---|---:|---:|---:|---:|\n"
)


def positions(encoder: Encoder, x: Tensor) -> Tensor:
    """[units, positions] What the last layer says of the only row, before its positions are averaged."""
    if isinstance(encoder, TokenEncoder):
        return encoder.encode(encoder.embed(encoder.patches(x)) + encoder.positions)[0].T
    assert isinstance(encoder, Averaged)
    return encoder.body(x)[0]


def reach(level: Level, name: str) -> int:
    """The most steps of the sequence that can change one position, by the gradient of the middle one and of the last.

    The convolutions do not normalise here. The mean and the variance of the row would take everything everywhere.
    """
    torch.manual_seed(0)
    x = torch.randn(1, level.inputs, level.length, requires_grad=True)
    units = positions(level.build(name, **PLAIN.get(name, {})), x)
    counts: list[int] = []
    for position in (units.shape[1] // 2, -1):
        some = units[:, position]
        (gradient,) = torch.autograd.grad((some * torch.randn(len(some))).sum(), x, retain_graph=True)
        counts.append(int((gradient != 0).any(1).sum()))
    return max(counts)


def table() -> str:
    lines: list[str] = []
    for name in sorted(NETWORKS):
        cells = [f"`{name}`"]
        for level in LEVELS:
            weights = sum(p.numel() for p in level.build(name).parameters())
            cells += [f"{weights:,}".replace(",", " "), f"{reach(level, name):,}".replace(",", " ")]
        lines.append(f"| {' | '.join(cells)} |\n")
    return HEAD + "".join(lines)


def written_again(document: str) -> str:
    before, rest = document.split(START)
    return before + START + "\n" + table() + "\n" + END + rest.split(END)[1]


if __name__ == "__main__":
    DOCUMENT.write_text(written_again(DOCUMENT.read_text()))
