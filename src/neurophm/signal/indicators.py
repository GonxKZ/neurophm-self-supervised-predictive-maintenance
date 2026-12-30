"""What the classic methods read from a record: a few numbers per channel, computed from the whole record at its rate.

Only `rms` says how strong the vibration is, and it is never an input of a model. The others do not change when the
signal is multiplied by a number. Whatever is a ratio is given as its base-10 logarithm: subtracting the healthy start
of a bearing then says how many times it has grown since.
"""

from itertools import pairwise

import numpy as np

from neurophm.contracts.arrays import Double, Single
from neurophm.contracts.signals import Geometry, Indicators, Signal
from neurophm.signal.definition import ENTROPY, PACKETS, SHAPE, WINDOWS
from neurophm.signal.entropy import multiscale_entropy
from neurophm.signal.level import rms
from neurophm.signal.lines import PARTS, read_lines
from neurophm.signal.quality import is_short, standard
from neurophm.signal.transforms import Real, spectral_kurtosis, welch
from neurophm.signal.wavelets import packet_energies
from neurophm.signal.windows import resample

_BANDS = tuple(pairwise(SHAPE.edges_hz))
_PLAIN = (
    "rms",
    "kurtosis",  # fourth moment: 3 in noise, and much more if there are shocks
    "crest",  # the farthest sample from the mean
    "skewness",  # third moment, as it is: it has a sign
    *(f"energy_{low:g}_{high:g}" for low, high in _BANDS),  # share of the energy between those two frequencies
    "centroid",  # centre of gravity of the spectrum, in hertz
    "flatness",  # geometric mean of the spectrum over the arithmetic one: 1 in noise and very little in a tone
    "spectral_kurtosis",  # of the frequency whose power changes the most in time
    *(f"packet_{node + 1}" for node in range(2**PACKETS.level)),  # share of the energy in each wavelet packet
    "shaft",  # how much the turns of the shaft stand out
    *PARTS,  # and the lines of a fault in each part
)
_ENTROPIES = tuple(f"entropy_{scale + 1}" for scale in range(ENTROPY.scales))


def indicators(signal: Signal, geometry: Geometry | None = None, *, entropy: bool = False) -> Indicators:
    """What cannot be measured is NaN.

    A flat channel and a short record only have their RMS, and a channel with something that is not a number has
    nothing. The lines of a fault need the geometry, the nominal speed and some twenty turns. The entropy costs from
    twice to twenty times as much as all the others together.
    """
    names = _PLAIN + _ENTROPIES if entropy else _PLAIN
    values = np.full((len(signal.channels), len(names)), np.nan)
    with np.errstate(invalid="ignore"):  # infinity minus itself, in a channel that has it
        values[:, 0] = rms(signal)
    x, alive = standard(signal)
    speed = None
    if alive.any() and not is_short(signal):
        found, speed = _measure(x, signal, geometry)
        if entropy:
            found |= dict(zip(_ENTROPIES, multiscale_entropy(x).T, strict=True))
        values[alive, 1:] = np.stack([found[name] for name in names[1:]], axis=1)
    return Indicators(values, names, speed)


def _measure(x: Single, signal: Signal, geometry: Geometry | None) -> tuple[dict[str, Double], float | None]:
    """Every indicator but the entropy, for channels without a mean and with an effective value of one."""
    found = moments(x) | shape(x, signal.rate_hz) | packets(x, signal.rate_hz)
    found["spectral_kurtosis"] = np.log10(spectral_kurtosis(x).max(axis=1) + 2)
    reading = None if signal.speed_hz is None else read_lines(x, signal.rate_hz, signal.speed_hz, geometry)
    if reading is None:
        return found | dict.fromkeys(("shaft", *PARTS), np.full(len(x), np.nan)), None
    return found | {"shaft": reading.shaft, **dict(zip(PARTS, reading.faults.T, strict=True))}, reading.speed_hz


def moments(x: Single) -> dict[str, Double]:
    double = x.astype(np.float64)
    square = double * double  # `double**4` goes through the function for any power, and takes ten times as long
    return {
        "kurtosis": np.log10((square * square).mean(axis=1)),
        "crest": np.log10(np.abs(double).max(axis=1)),
        "skewness": (square * double).mean(axis=1),
    }


def shape(x: Single, rate_hz: float) -> dict[str, Double]:
    """How the energy is shared out between the first and the last edge, which are the same for every dataset."""
    power = welch(x, rate_hz)
    hertz = np.linspace(0, rate_hz / 2, power.shape[1])
    inside = (hertz > 0) & (hertz < SHAPE.edges_hz[-1])  # each window of Welch has no mean, so nothing is lost at 0
    shares, hertz = _shares(power[:, inside]), hertz[inside]
    found = {
        "centroid": np.log10(shares @ hertz),
        "flatness": _logarithm(shares * len(hertz)).mean(axis=1),
    }
    for low, high in _BANDS:
        there = high <= rate_hz / 2
        share = shares[:, (hertz >= low) & (hertz < high)].sum(axis=1)
        found[f"energy_{low:g}_{high:g}"] = _logarithm(share) if there else np.full(len(x), np.nan)
    return found


def packets(x: Single, rate_hz: float) -> dict[str, Double]:
    """The energy of the wavelet packets at the common rate, so that each one holds the same band in every dataset."""
    even = resample(Signal(x, rate_hz, tuple(map(str, range(len(x))))), WINDOWS.rate_hz).samples
    shares = _shares(packet_energies(even))
    return {f"packet_{node}": _logarithm(share) for node, share in enumerate(shares.T, start=1)}


def _shares(energy: Real) -> Double:
    """[channels, parts] Of the total of each channel."""
    double = energy.astype(np.float64)
    return double / double.sum(axis=1, keepdims=True)


def _logarithm(share: Double) -> Double:
    return np.log10(np.maximum(share, SHAPE.least))
