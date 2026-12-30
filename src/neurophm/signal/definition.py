"""Every parameter that changes a result, in one place: a library never decides one of them."""

import hashlib
import json
import math
from dataclasses import asdict, dataclass

type Band = tuple[float, float]  # from the first frequency, in hertz, to just below the second


@dataclass(frozen=True, slots=True)
class Windows:
    """Short stretches of a record at a common rate, which is what the networks read."""

    rate_hz: float = 25_600.0
    length: int = 2560
    terms: int = 1000  # the two rates are related by a fraction, and this is its largest denominator
    crossings: int = 10  # zeros of the low-pass filter on each side, at the slower of the two rates
    beta: float = 5.0  # of its Kaiser window
    revision: int = 1  # goes up when the code gives another result with the same parameters


@dataclass(frozen=True, slots=True)
class Checks:
    """From where on something in a record is worth a warning. They change nothing in the signal."""

    least_samples: int = 2560  # with fewer, most indicators do not exist
    least_seconds: float = 0.1  # one window of the networks
    least_values: int = 16  # different ones: a sensor of a stopped machine only moves between three or four
    repeated: float = 3.0  # times as often as the next value: the highest one is then the limit of the sensor
    neighbours: int = 11  # samples whose median says where the one in the middle should be
    peak: float = 8.0  # distance to that median, over the effective value of the record
    quiet: float = 0.25  # share of that distance that none of its neighbours reaches
    revision: int = 1


@dataclass(frozen=True, slots=True)
class Welch:
    """Windows that overlap by half, each without its own mean."""

    length: int = 1024
    short_record: int = 2560  # samples; up to here, the average needs more windows and they are shorter
    short_length: int = 512
    revision: int = 1


@dataclass(frozen=True, slots=True)
class Stft:
    """Only the windows that are whole, without padding the ends."""

    length: int = 256
    hop: int = 64
    revision: int = 1


@dataclass(frozen=True, slots=True)
class Scalogram:
    """Morlet wavelets whose frequencies grow in a geometric progression."""

    frequencies: int = 64
    lowest: float = 0.01  # both ends as a share of the sampling rate
    highest: float = 0.45
    cells: int = 256
    omega: float = 6.0  # radians that the wavelet turns while its envelope falls to exp(-1/2)
    reach: float = 6.07  # how far from its centre each wavelet is computed, in the same unit
    least_samples: int = 4  # averaged in each cell
    revision: int = 1


@dataclass(frozen=True, slots=True)
class Packets:
    """Wavelet packets, with the record taken as periodic so that they keep its energy."""

    wavelet: str = "db8"
    level: int = 3
    revision: int = 1


@dataclass(frozen=True, slots=True)
class Cleaning:
    """Soft threshold on the wavelet coefficients. It hides part of a fault and is only here to be compared."""

    wavelet: str = "db8"
    level: int = 5
    gaussian: float = 0.6745  # median of the absolute value of a normal variable of variance one
    revision: int = 1


@dataclass(frozen=True, slots=True)
class BandPass:
    """Butterworth filter, applied forwards and backwards."""

    order: int = 4
    edge: float = 3.0  # length of the reflection at each end, times the inverse of the width of the band
    revision: int = 1


@dataclass(frozen=True, slots=True)
class Hampel:
    """Distance of each sample to the median of the window around it."""

    length: int = 11
    gaussian: float = 1.4826  # from the median of the distances to a standard deviation
    threshold: float = 3.0
    revision: int = 1


@dataclass(frozen=True, slots=True)
class Entropy:
    """Sample entropy with templates of two samples, over means of blocks of 1 to `scales` samples."""

    samples: int = 2560  # from the start of the record: the cost grows with their square
    tolerance: float = 0.2  # of their standard deviation, measured once and the same for every scale
    scales: int = 5
    revision: int = 1


@dataclass(frozen=True, slots=True)
class Lines:
    """Where the turns of the shaft and the strikes of a fault are looked for, and what each line is compared with."""

    band: Band = (0.0, math.inf)  # of the envelope: nothing is left out
    finer: int = 4  # steps of the search for each one that the length of the record can tell apart
    least_turns: float = 20.0  # in fewer, the lines of the bearing run into the multiples of the shaft
    slack: float = 0.05  # of the nominal speed: the real one is less than that away from it
    stands_out: float = 3.0  # times over its surroundings: below that, a peak of the shaft is only noise
    margin: float = 0.05  # of each formula: the contact angle changes with the load
    apart: float = 0.02  # turns between a line and the nearest multiple of the shaft
    lobe: float = 2.0  # the same, times what the length of the record can tell apart: half the width of a peak
    around: float = 0.25  # turns on each side of a line that say how high the noise is there
    least_around: int = 8  # and never fewer than this, times what the record can tell apart
    revision: int = 1


@dataclass(frozen=True, slots=True)
class OrderSpectrum:
    """The spectrum of the envelope of a whole record, in cells of the same width in times per turn."""

    band: Band = (0.0, math.inf)
    highest: float = 64.0  # times per turn
    finer: int = 4  # values of the spectrum for each one that the length of the record can tell apart
    revision: int = 1


@dataclass(frozen=True, slots=True)
class Shape:
    """How the energy of a record is shared out among frequencies that every dataset has."""

    edges_hz: tuple[float, ...] = (0.0, 300.0, 600.0, 1200.0, 2500.0, 5000.0, 10_000.0)
    least: float = 1e-6  # share of the energy under which there is nothing but rounding
    revision: int = 1


WINDOWS = Windows()
CHECKS = Checks()
WELCH = Welch()
STFT = Stft()
SCALOGRAM = Scalogram()
PACKETS = Packets()
CLEANING = Cleaning()
BAND_PASS = BandPass()
HAMPEL = Hampel()
ENTROPY = Entropy()
LINES = Lines()
ORDER_SPECTRUM = OrderSpectrum()
SHAPE = Shape()


def signal_version() -> str:
    """SHA-256 of every parameter that changes an indicator. A table or a model with another version is rejected."""
    parts = (
        WINDOWS,
        CHECKS,
        WELCH,
        STFT,
        SCALOGRAM,
        PACKETS,
        CLEANING,
        BAND_PASS,
        HAMPEL,
        ENTROPY,
        LINES,
        ORDER_SPECTRUM,
        SHAPE,
    )
    definitions = {type(part).__name__: asdict(part) for part in parts}
    return hashlib.sha256(json.dumps(definitions, sort_keys=True).encode()).hexdigest()
