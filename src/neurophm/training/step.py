"""One training step, recorded once as a CUDA graph and replayed, so that a busy processor does not slow it."""

import math
from typing import Annotated

import torch
from pydantic import Field
from torch import Tensor, nn

from neurophm.config import Strict
from neurophm.contracts.nn import Objective, Sampler

type Count = Annotated[int, Field(ge=1)]
type Positive = Annotated[float, Field(gt=0)]
type Share = Annotated[float, Field(ge=0, lt=1)]


class Plan(Strict):
    """AdamW with a linear rise and half a cosine. It is part of the configuration, so run.json keeps every value."""

    steps: Count
    batch: Count = 256
    rate: Annotated[float, Field(gt=0, le=1)] = 5e-4
    decay: Share = 0.05
    warmup: Share = 0.1  # share of the steps in which the rate rises
    floor: Share = 0.01  # last rate, as a share of the highest one
    clip: Positive = 1.0  # largest norm of the gradient

    def rates(self, device: torch.device) -> Tensor:
        """[steps] The learning rate of every step."""
        rise = max(1, round(self.steps * self.warmup))
        fall = max(1, self.steps - rise)
        curve = [
            (i + 1) / rise
            if i < rise
            else self.floor + (1 - self.floor) * (1 + math.cos(math.pi * (i - rise) / fall)) / 2
            for i in range(self.steps)
        ]
        return self.rate * torch.tensor(curve, device=device)


class Trainer:
    WARM = 3  # steps launched from Python before recording: the optimiser creates its state in them

    def __init__(
        self, objective: Objective, sampler: Sampler, plan: Plan, generator: torch.Generator, *, record: bool = True
    ) -> None:
        self.objective, self.sampler, self.plan, self.generator = objective, sampler, plan, generator
        device = generator.device
        self.record = record and device.type == "cuda"
        self.device = device
        self.rates = plan.rates(device)
        self.weights = [p for p in objective.parameters() if p.requires_grad]
        fast = device.type == "cuda"
        self.optimiser = torch.optim.AdamW(
            self.weights, torch.tensor(plan.rate, device=device), weight_decay=plan.decay, foreach=fast, capturable=fast
        )
        self.step = torch.zeros((), dtype=torch.long, device=device)
        self.done = 0
        self.graph: torch.cuda.CUDAGraph | None = None
        self.last: dict[str, Tensor] = {}

    def _once(self) -> None:
        rate: Tensor = self.optimiser.param_groups[0]["lr"]
        rate.copy_(self.rates.index_select(0, self.step[None])[0])
        batch = self.sampler.batch(self.plan.batch, self.objective.pairing, self.generator)
        with torch.autocast(self.device.type, torch.bfloat16, enabled=self.device.type == "cuda", cache_enabled=False):
            terms = self.objective.losses(batch, self.generator)
        torch.stack(list(terms.values())).sum().backward()
        nn.utils.clip_grad_norm_(self.weights, self.plan.clip)
        self.optimiser.step()
        self.objective.after_step(self.step / self.plan.steps)
        with torch.no_grad():
            if self.last:
                for name, value in terms.items():
                    self.last[name].copy_(value)
            else:
                self.last = {name: value.detach().clone() for name, value in terms.items()}
            self.step.add_(1)

    def advance(self, until: int) -> dict[str, float]:
        """Trains up to step `until` and returns the last value of each term."""
        while self.done < until:
            if self.graph is not None:
                self.graph.replay()
            elif self.record and self.done >= self.WARM:
                self.optimiser.zero_grad(set_to_none=True)
                graph = torch.cuda.CUDAGraph()
                graph.register_generator_state(self.generator)
                with torch.cuda.graph(graph):
                    self._once()
                graph.replay()  # recording runs nothing: this is the step itself
                self.graph = graph
            else:
                self.optimiser.zero_grad(set_to_none=True)
                self._once()
            self.done += 1
        return {name: value.item() for name, value in self.last.items()}
