"""Running time: a machine that is stopped does not wear."""

import numpy as np

from neurophm.contracts.arrays import Double
from neurophm.contracts.health import HealthRule


def running_minutes(elapsed: Double, rule: HealthRule) -> Double:
    """Minutes of work at each record. A longer pause than `longest_gap_minutes` adds only that much.

    `elapsed` counts real minutes from the first record and must be in increasing order.
    """
    return np.cumsum(np.minimum(np.diff(elapsed, prepend=elapsed[:1]), rule.longest_gap_minutes))
