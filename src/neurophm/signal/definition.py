"""Every parameter that changes a result, in one place: a library never decides one of them."""

import hashlib
import json
from dataclasses import asdict, dataclass


@dataclass(frozen=True, slots=True)
class Windows:
    """Short stretches of a record at a common rate, which is what the networks read."""

    rate_hz: float = 25_600.0
    length: int = 2560
    terms: int = 1000  # the two rates are related by a fraction, and this is its largest denominator
    crossings: int = 10  # zeros of the low-pass filter on each side, at the slower of the two rates
    beta: float = 5.0  # of its Kaiser window
    revision: int = 1  # goes up when the code gives another result with the same parameters


WINDOWS = Windows()


def signal_version() -> str:
    """SHA-256 of every parameter that changes an indicator. A table or a model with another version is rejected."""
    definitions = {"windows": asdict(WINDOWS)}
    return hashlib.sha256(json.dumps(definitions, sort_keys=True).encode()).hexdigest()
