"""One training step, recorded once as a CUDA graph and replayed, so that a busy processor does not slow it."""

import math
from typing import Annotated, Any

import torch
from pydantic import Field
from torch import Tensor, nn

from neurophm.config import Strict
from neurophm.contracts.nn import Objective, Sampler

type Count = Annotated[int, Field(ge=1)]
type Positive = Annotated[float, Field(gt=0)]
type Share = Annotated[float, Field(ge=0, lt=1)]


def best_device() -> str:
    """The GPU, if this process can see one."""
    return "cuda" if torch.cuda.is_available() else "cpu"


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
    WARM = 3  # steps launched from Python before recording: what PyTorch creates on its first use cannot be recorded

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
        self.launched = 0  # by this process; another one may have done the steps before them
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
            elif self.record and self.launched >= self.WARM:
                self.optimiser.zero_grad(set_to_none=True)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    self._once()
                graph.replay()  # recording runs nothing: this is the step itself
                self.graph = graph
            else:
                self.optimiser.zero_grad(set_to_none=True)
                self._once()
                self.launched += 1
            self.done += 1
        return {name: value.item() for name, value in self.last.items()}

    def state(self) -> dict[str, Any]:
        """Everything that the next step depends on, in values that can be read without running anything."""
        generators = {"own": self.generator.get_state(), "cpu": torch.get_rng_state()}
        if self.device.type == "cuda":
            generators["cuda"] = torch.cuda.get_rng_state(self.device)
        return {
            "plan": self.plan.model_dump(),
            "seed": self.generator.initial_seed(),
            "step": self.done,
            "objective": self.objective.state_dict(),  # with its slow copy, if it has one
            "optimiser": self.optimiser.state_dict(),
            "generators": generators,
        }

    def restore(self, state: dict[str, Any]) -> None:
        """Leaves everything as it was when `state` was taken. It has to be called before the first step."""
        self.objective.load_state_dict(state["objective"])
        self.optimiser.load_state_dict(state["optimiser"])
        self.done = state["step"]
        self.step.fill_(self.done)
        generators = {name: value.cpu() for name, value in state["generators"].items()}
        self.generator.set_state(generators["own"])
        torch.set_rng_state(generators["cpu"])
        if self.device.type == "cuda":
            torch.cuda.set_rng_state(generators["cuda"], self.device)
