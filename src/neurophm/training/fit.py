"""The training loop: it goes on from where it was cut, and stops when its turn is over."""

import math
import time
from collections.abc import Callable, Mapping
from pathlib import Path

import torch

from neurophm.contracts.nn import Objective, Sampler
from neurophm.training.checkpoints import load_training, save_training
from neurophm.training.step import Plan, Trainer

SECONDS = 30.0  # of work that are lost, at most, if the process dies
_POINTS = 50  # times that a training notes its losses and looks at the clock


def fit(
    objective: Objective,
    sampler: Sampler,
    plan: Plan,
    seed: int,
    *,
    folder: Path,
    time_is_up: Callable[[], bool],
    log: Callable[[int, Mapping[str, float]], None] | None = None,
) -> bool:
    """Trains, or continues from the last checkpoint of `folder`. False if the turn ended before the last step.

    It works on the device where `objective` is. The seed decides what is drawn while it trains; the initial weights
    are those that `objective` already has. When it ends it deletes the checkpoint.
    """
    device = next(objective.parameters()).device
    torch.manual_seed(seed)  # for a network that draws from the common generators
    trainer = Trainer(objective, sampler, plan, torch.Generator(device).manual_seed(seed))
    checkpoint = folder / "training.pt"
    if checkpoint.exists():
        load_training(trainer, checkpoint)
    stride = max(1, plan.steps // _POINTS)
    saved = time.monotonic()
    while trainer.done < plan.steps:
        values = trainer.advance(min(trainer.done + stride, plan.steps))
        for name, value in values.items():
            if not math.isfinite(value):
                raise FloatingPointError(f"{name} is {value} at step {trainer.done}")
        if log is not None:
            log(trainer.done, values)
        if trainer.done < plan.steps:
            over = time_is_up()
            if over or time.monotonic() - saved >= SECONDS:
                save_training(trainer, checkpoint)
                saved = time.monotonic()
            if over:
                return False
    checkpoint.unlink(missing_ok=True)
    return True
