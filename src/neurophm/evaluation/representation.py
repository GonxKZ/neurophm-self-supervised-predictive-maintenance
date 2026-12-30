"""What the shape of a representation says before any label is used."""

import math

import numpy as np

from neurophm.contracts.arrays import Double, Index, Single

_TINY = 1e-7
_LEAST_ROWS = 4  # of one bearing, to compare its rows with each other without bias


def effective_rank(vectors: Single) -> float:
    """How many directions a representation really uses (RankMe): the exponential of the entropy of its spectrum."""
    values = np.linalg.svd(vectors.astype(np.float64), compute_uv=False)
    share = values / (values.sum() + _TINY) + _TINY
    return math.exp(-float(share @ np.log(share)))


def within_bearing(vectors: Single, bearings: Index) -> float:
    """Share of the variance found inside the bearings. Near zero, a vector only says which bearing it is.

    Every bearing weighs the same, however long it lasted. If nothing changes at all, the share is zero.
    """
    own = [vectors[rows].astype(np.float64) for rows in _groups(bearings)]
    inside = float(np.mean([np.square(rows - rows.mean(axis=0)).sum(axis=1).mean() for rows in own]))
    centres = np.stack([rows.mean(axis=0) for rows in own])
    between = float(np.square(centres - centres.mean(axis=0)).sum(axis=1).mean())
    return inside / (inside + between) if inside + between > 0 else 0.0


def cka(first: Single, second: Single, bearings: Index) -> float:
    """Whether two networks place the same rows alike: 1 if they do, around 0 if they have nothing in common.

    It is the unbiased version, after removing the mean of each bearing. Without the first, two random matrices with
    more columns than rows look alike; without the second, so do two networks that only tell the bearings apart. Use
    rows that are far apart in time: everything that changes slowly looks alike.
    """
    one, other = _similarity(first, bearings), _similarity(second, bearings)
    scale = math.sqrt(float(np.square(one).sum()) * float(np.square(other).sum()))
    return float((one * other).sum()) / scale if scale > 0 else 0.0


def _groups(bearings: Index) -> list[Index]:
    return [np.flatnonzero(bearings == bearing) for bearing in np.unique(bearings)]


def _similarity(vectors: Single, bearings: Index) -> Double:
    """[rows, rows] The products of the vectors, centred in each bearing in such a way that chance adds up to zero.

    Subtracting the mean of a bearing makes its rows look a little like each other in any representation. Between two
    bearings that does not happen; inside one, it is what the U-centring of Székely and Rizzo corrects.
    """
    values = vectors.astype(np.float64)
    products = values @ values.T
    centred = np.zeros_like(products)
    groups = _groups(bearings)
    for own in groups:
        for other in groups:
            block = products[np.ix_(own, other)]
            if own is not other:
                block = block - block.mean(axis=0) - block.mean(axis=1, keepdims=True) + block.mean()
            elif len(own) >= _LEAST_ROWS:
                n = len(own)
                np.fill_diagonal(block, 0)
                sums = block.sum(axis=0) / (n - 2)
                block = block - sums - sums[:, None] + block.sum() / ((n - 1) * (n - 2))
                np.fill_diagonal(block, 0)
            else:
                block = np.zeros_like(block)
            centred[np.ix_(own, other)] = block
    return centred
