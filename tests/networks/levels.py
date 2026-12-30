"""The two levels of the model, with the parameters that each network takes at each of them."""

from collections.abc import Mapping
from dataclasses import dataclass

from pydantic import JsonValue

from neurophm.components import create
from neurophm.config import Choice
from neurophm.contracts.nn import Encoder


@dataclass(frozen=True, slots=True)
class Level:
    name: str
    inputs: int
    length: int
    weights: tuple[int, int]  # the fewest and the most that a network may have
    params: Mapping[str, dict[str, JsonValue]]  # of the networks that do not use their defaults

    def build(self, network: str, **changes: JsonValue) -> Encoder:
        choice = Choice(name=network, params=self.params.get(network, {}) | changes)
        return create("networks", choice, Encoder, inputs=self.inputs, length=self.length)


RECORD = Level(
    name="record",  # a window of 0.1 s of one channel
    inputs=1,
    length=2560,
    weights=(600_000, 1_000_000),
    params={},
)
TREND = Level(
    name="trend",  # sixteen steps of a bearing, with forty columns
    inputs=40,
    length=16,
    weights=(0, 150_000),
    params={
        "cnn1d": {
            "channels": [64, 64, 64],
            "first": {"kernel": 5, "stride": 1},
            "rest": {"kernel": 7, "stride": 1},
            "normalise": False,
            "width": 64,
        },
        "gru": {"frame": 1, "width": 64, "depth": 1},
        "lstm": {"frame": 1, "width": 64, "depth": 1},
        "patch_transformer": {"patch": 1, "width": 64, "depth": 2},
        "resnet1d": {
            "channels": [48, 64],
            "first": {"kernel": 3, "stride": 1},
            "rest": {"kernel": 3, "stride": 1},
            "normalise": False,
            "width": 64,
        },
        "tcn": {"frame": 1, "channels": 64, "levels": 3, "kernel": 3, "width": 64},
    },
)
LEVELS = (RECORD, TREND)
NETWORKS = tuple(TREND.params)
