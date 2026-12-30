"""The speed of the shaft and the lines of a fault, both measured in the signal.

A damaged race or ball strikes a fixed number of times per turn, and the geometry of the bearing says how many. The
strikes make the housing ring, so they appear in the spectrum of the envelope as a line with companions: its multiples,
or copies of it moved by the turns of whatever carries the damage. Two things are not as in the catalogue. The shaft
turns up to a few per cent slower than its nominal speed, and the contact angle, which the formula needs, changes with
the load. So the speed is measured first, and then each line is looked for around its formula.
"""

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from neurophm.contracts.arrays import Double, Index
from neurophm.contracts.signals import Geometry
from neurophm.signal.definition import LINES, Lines
from neurophm.signal.transforms import Real, envelope_spectrum, spectrum

PARTS = ("outer", "inner", "ball")


@dataclass(frozen=True, slots=True)
class Reading:
    """What the lines of one record say. A height is how many times a line stands out, as a base-10 logarithm."""

    speed_hz: float | None  # None if no peak of the shaft stands out, and then the nominal one is used
    shaft: Double  # [channels] mean height of the first two multiples of the speed
    faults: Double  # [channels, parts] mean height of the line of each part and its companions
    orders: Double  # [channels, parts] strikes per turn at which each line was found


def read_lines(
    x: Real, rate_hz: float, nominal_hz: float, geometry: Geometry | None = None, by: Lines = LINES
) -> Reading | None:
    """`x` holds the channels of one record. None if it lasts too few turns to tell the lines apart.

    White noise gives heights of about 0.25 and not of 0, because each search keeps the best of many places.
    """
    seconds = x.shape[-1] / rate_hz
    turns = nominal_hz * seconds
    if turns < by.least_turns:
        return None
    searches = [] if geometry is None else [search(geometry, part, turns, by) for part in PARTS]
    highest = max([2.0, *(float(lines.max(initial=0)) for _, lines in searches)])
    up_to = highest * nominal_hz * (1 + by.slack)
    spectra = [
        spectrum(x, rate_hz, up_to, finer=by.finer),
        envelope_spectrum(x, rate_hz, by.band, up_to, finer=by.finer),
    ]
    around = by.finer * max(by.least_around, round(by.around * turns))
    ratios = np.stack([stand_out(values, around) for values in spectra], axis=1)  # [channels, spectra, frequencies]

    per_hz = by.finer * seconds
    speeds = np.arange(nominal_hz * (1 - by.slack), nominal_hz * (1 + by.slack), 0.5 / per_hz)
    peaks = ratios[..., _steps(np.outer([1, 2], speeds) * per_hz)].mean(axis=(0, 1))  # [first and second, speeds]
    best = int(np.maximum(peaks, by.stands_out).prod(axis=0).argmax())
    found = bool(peaks[:, best].max() > by.stands_out)
    speed = float(speeds[best]) if found else nominal_hz
    shaft = _height(ratios[..., _steps(np.array([1, 2]) * speed * per_hz)].mean(axis=1)).mean(axis=1)

    faults = np.full((len(x), len(PARTS)), np.nan)
    orders = np.full((len(x), len(PARTS)), np.nan)
    for at, (places, lines) in enumerate(searches):
        if len(places):
            scores = _height(ratios[:, 1, _steps(lines * speed * per_hz)]).mean(axis=-1)
            faults[:, at] = scores.max(axis=-1)
            orders[:, at] = places[scores.argmax(axis=-1)]
    return Reading(speed if found else None, shaft, faults, orders)


def search(geometry: Geometry, part: str, turns: float, by: Lines = LINES) -> tuple[Double, Double]:
    """The strikes per turn to try, and for each one the lines that such a fault would have: [places, lines]."""
    orders = geometry.orders()
    formula = getattr(orders, part)
    places = np.arange(formula * (1 - by.margin), formula * (1 + by.margin), 1 / (by.finer * turns))
    places = places[np.abs(places - np.rint(places)) > max(by.apart, by.lobe / turns)]
    match part:
        case "outer":  # the race does not move, and every strike is like the others
            lines = [places, 2 * places, 3 * places]
        case "inner":  # the damage goes in and out of the loaded zone once per turn
            lines = [places, places - 1, places + 1, 2 * places]
        case _:  # and that of a ball, once per turn of the cage
            lines = [places, places - orders.cage, places + orders.cage, 2 * places]
    return places, np.stack(lines, axis=-1)


def stand_out(values: Real, around: int) -> Double:
    """[..., frequencies] How many times each value is the median of those around it.

    The median is computed every half a window, and a straight line joins each one with the next.
    """
    around = min(around, (values.shape[-1] - 1) // 2)
    every = max(around // 2, 1)
    medians = np.median(sliding_window_view(values, 2 * around + 1, axis=-1)[..., ::every, :], axis=-1)
    centres = around + every * np.arange(medians.shape[-1], dtype=np.float64)
    places = np.arange(values.shape[-1], dtype=np.float64)
    level = np.apply_along_axis(lambda row: np.interp(places, centres, row), -1, medians)
    return np.divide(values, level, out=np.ones(values.shape), where=level > 0)


def _steps(places: Double) -> Index:
    return np.rint(places).astype(np.int64)


def _height(ratios: Double) -> Double:
    """What is lower than its surroundings is only noise, and how much lower means nothing."""
    return np.log10(np.maximum(ratios, 1))
