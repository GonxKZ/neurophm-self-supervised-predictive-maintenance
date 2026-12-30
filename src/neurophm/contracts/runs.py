"""What each run leaves on disk. Tables are always generated from these files."""

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Annotated, Literal, NamedTuple, Protocol, runtime_checkable

from pydantic import AwareDatetime, Field, JsonValue, field_validator

from neurophm.config import Choice, Strict

type Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
type Seed = Annotated[int, Field(ge=0, lt=2**32)]  # what PyTorch, NumPy and scikit-learn all admit


class Code(Strict):
    commit: str | None  # None if the package does not run from its repository
    dirty: bool  # True if that commit is not all: something was not saved in Git, or there is no commit
    lock_sha256: Sha256 | None
    source_sha256: Sha256  # of the modules of the package: the turns of a run never mix two versions of them


class Data(Strict):
    inputs: dict[str, Sha256] = Field(default_factory=dict[str, str])  # what `Recorder.uses` noted
    splits_sha256: Sha256 | None = None
    health_sha256: Sha256 | None = None
    protocol_sha256: Sha256 | None = None  # None until protocol/PROTOCOL.md exists
    signal_version: Sha256


class Environment(Strict):
    python: str
    cpu: str
    gpu: str | None  # None if the run did not use it
    torch: str | None
    cuda: str | None
    precision: Literal["float32", "bfloat16"]  # of the networks; signals and SIGReg never go below float32
    backend: Literal["python", "native"]


class Timing(Strict):
    started_at: AwareDatetime
    finished_at: AwareDatetime | None = None
    wall_s: float = 0.0  # of its turns, without those whose process died before noting it
    gpu_s: float = 0.0  # of the turns that used the GPU
    resumed: int = 0


class Memory(Strict):
    rss_peak_mib: float = 0.0
    gpu_peak_mib: float = 0.0


class RunRecord(Strict):
    """run.json. It is written when the run starts and replaced when it ends."""

    schema_version: Literal[1] = 1
    id: Annotated[str, Field(pattern=r"^[0-9]{8}-[0-9]{6}-[a-z0-9-]+$")]
    status: Literal["running", "interrupted", "done", "failed"]
    command: tuple[str, ...]  # without the path of the interpreter or of the personal folder
    code: Code
    config: dict[str, JsonValue]  # the `ExperimentFile` with every default (`components.resolve`), without `minutes`
    config_sha256: Sha256
    seeds: tuple[int, ...]
    data: Data
    environment: Environment
    time: Timing
    memory: Memory = Memory()
    artifacts: dict[str, Sha256] = Field(default_factory=dict[str, str])


class Measure(NamedTuple):
    """One line of measures.csv. Means, intervals and paired comparisons are all computed from these."""

    method: str  # "rms_line": the name that the tables and the hypotheses use
    seed: int
    split: str  # "xjtu-life/group-1"
    bearing: str  # "*" when the value belongs to the whole test side, such as PR-AUC, C-index or the parameters
    metric: str  # "mae_256"
    value: float
    labels: int = 0  # labelled units that the model saw: bearings, bearing models in HUST, engines in C-MAPSS
    draw: int = 0  # which of the fixed label orders chose them
    setting: str = ""  # what was changed on purpose: "noise=10", "missing=0.3"


class ExperimentFile(Strict):
    """configs/<topic>/<name>.toml."""

    experiment: Choice
    seeds: Annotated[tuple[Seed, ...], Field(min_length=1)]
    minutes: Annotated[float, Field(gt=0)] | None = None  # length of a turn, which changes no measure; None: no limit

    @field_validator("seeds")
    @classmethod
    def _each_one_once(cls, seeds: tuple[int, ...]) -> tuple[int, ...]:
        if len(set(seeds)) != len(seeds):
            raise ValueError(f"a seed is repeated: {', '.join(map(str, seeds))}")
        return seeds


@runtime_checkable
class Recorder(Protocol):
    """What an experiment may do with its run. The command `experiment` creates it, closes it and handles failures.

    An experiment is a list of units of work, such as "masked_autoencoder/seed-0/group-1". A run that is cut and
    launched again skips the finished ones, so that its measures are the same as without the cut.
    """

    directory: Path
    seeds: tuple[int, ...]

    def uses(self, name: str, sha256: str) -> None:
        """Notes the fingerprint of a dataset, a table of features or an encoder before reading it."""
        ...

    def finished(self, unit: str) -> bool: ...
    def measure(self, unit: str, rows: Iterable[Measure]) -> None:
        """Writes all the measures of a unit and marks it as finished, or writes nothing."""
        ...

    def log(self, unit: str, step: int, values: Mapping[str, float]) -> None:
        """One line of metrics.jsonl."""
        ...

    def artifact(self, path: Path) -> None:
        """Notes a file of `directory` with its SHA-256."""
        ...

    def time_is_up(self) -> bool:
        """True when the turn is over: the experiment saves its state and returns, and the run stays `interrupted`."""
        ...


@runtime_checkable
class Experiment(Protocol):
    """What each module of `neurophm.experiments` builds. Running it again continues where it stopped."""

    def run(self, recorder: Recorder) -> None: ...
