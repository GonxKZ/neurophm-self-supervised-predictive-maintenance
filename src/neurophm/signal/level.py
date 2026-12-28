"""The level of vibration, the simplest indicator and the one that the alarm uses."""

import numpy as np

from neurophm.contracts.arrays import Double
from neurophm.contracts.signals import Signal


def rms(signal: Signal) -> Double:
    """[channels] Effective value of each channel, with the mean removed."""
    return signal.samples.std(axis=1, dtype=np.float64)
