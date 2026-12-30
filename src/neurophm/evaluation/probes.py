"""Small models that say what a representation already knows. The representation itself is not trained here."""

from typing import Protocol, Self, cast

import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

from neurophm.contracts.arrays import Double, Flags, Index, Single

_MOST_ROWS = 60  # of each bearing and side: neighbouring rows are almost the same row


class _Classifier(Protocol):
    """What is used of scikit-learn, which has no types."""

    classes_: Index

    def fit(self, X: Double, y: Index, sample_weight: Double) -> Self: ...  # noqa: N803 - its own name
    def predict_proba(self, X: Double) -> Double: ...  # noqa: N803


class _Neighbours(Protocol):
    classes_: Index

    def fit(self, X: Double, y: Index) -> Self: ...  # noqa: N803
    def predict_proba(self, X: Double) -> Double: ...  # noqa: N803


def linear_probe(
    train: Single, labels: Index, weights: Double, test: Single, *, classes: int | None = None, strength: float = 1.0
) -> Double:
    """[rows of `test`, classes] A logistic regression on the vectors as they are.

    Give every bearing the same total weight. `classes` is needed if the last ones may have no labelled row, and those
    get a zero. `strength` is the C of scikit-learn: a smaller one keeps the weights shorter.
    """
    scaled, asked = _scaled(train, weights, test)
    if len(np.unique(labels)) == 1:
        return _in_place(np.ones((len(test), 1)), labels[:1], classes or int(labels.max()) + 1)
    model = cast("_Classifier", LogisticRegression(C=strength, max_iter=2000))
    model.fit(scaled, labels, weights * len(weights) / weights.sum())
    return _in_place(model.predict_proba(asked), model.classes_, classes or int(labels.max()) + 1)


def nearest_probe(train: Single, labels: Index, test: Single, neighbours: int, *, classes: int | None = None) -> Double:
    """[rows of `test`, classes] What the vectors that point in the most similar direction are."""
    scaled, asked = _scaled(train, np.ones(len(train)), test)
    model = KNeighborsClassifier(n_neighbors=min(neighbours, len(train)), metric="cosine")
    found = cast("_Neighbours", model).fit(scaled, labels)
    return _in_place(found.predict_proba(asked), found.classes_, classes or int(labels.max()) + 1)


def identity_probe(vectors: Single, bearings: Index, minutes: Double, *, gap: float = 16.0) -> Double:
    """[bearings] Share of the later rows of each one that a probe fitted on the earlier ones gives to it.

    Pass only rows from before the wear. Chance is one over the number of bearings. Between the two halves `gap`
    minutes are left out, because a vector of the trend reads sixteen rows and the two sides would share some. A
    bearing with less than that is scored with its last row. The order is that of `np.unique(bearings)`.
    """
    names, owner = np.unique(bearings, return_inverse=True)
    earlier: list[Index] = []
    later: list[Index] = []
    for name in range(len(names)):
        rows = np.flatnonzero(owner == name)
        rows = rows[np.argsort(minutes[rows], kind="stable")]
        if len(rows) < 2:
            raise ValueError(f"bearing {names[name]} has {len(rows)} rows, and one half has to recognise the other")
        half = rows[: len(rows) // 2]
        far = rows[minutes[rows] > minutes[half[-1]] + gap]
        earlier.append(_spread(half))
        later.append(far if len(far) else rows[-1:])
    known, asked = np.concatenate(earlier), np.concatenate(later)
    answers = linear_probe(vectors[known], owner[known], _even(owner[known]), vectors[asked]).argmax(axis=1)
    return np.array([(answers[owner[asked] == name] == name).mean() for name in range(len(names))])


def fifths(minutes: Double, end: float) -> Index:
    """The labels of `state_probe`: 0 in the first fifth of the life of a bearing, 1 in the last one and -1 between.

    They come from the clock alone. With the level or the alarm, a probe that reads the level would be right by
    construction.
    """
    spent = (minutes - minutes[0]) / (end - minutes[0])
    return np.where(spent <= 0.2, 0, np.where(spent >= 0.8, 1, -1))


def state_probe(vectors: Single, bearings: Index, states: Index) -> Double:
    """[bearings] AUROC between the first and the last fifth of its life, with a probe that has not seen it."""
    names, owner = np.unique(bearings, return_inverse=True)
    found = np.empty(len(names))
    for name in range(len(names)):
        others = [
            _spread(np.flatnonzero((owner == other) & (states == state)))
            for other in range(len(names))
            if other != name
            for state in (0, 1)
        ]
        known, asked = np.concatenate(others), np.flatnonzero((owner == name) & (states >= 0))
        weights = _even(2 * owner[known] + states[known])
        answers = linear_probe(vectors[known], states[known], weights, vectors[asked], classes=2, strength=0.1)
        found[name] = _auroc(states[asked] == 1, answers[:, 1])
    return found


def _auroc(positive: Flags, scores: Double) -> float:
    """How often a positive row gets more than a negative one; a tie counts as a half."""
    ranks, count = stats.rankdata(scores), int(positive.sum())
    if not 0 < count < len(positive):
        raise ValueError("a bearing has no row in one of the two fifths of its life")
    return float((ranks[positive].sum() - count * (count + 1) / 2) / (count * (len(positive) - count)))


def _spread(rows: Index) -> Index:
    """Up to `_MOST_ROWS`, evenly spaced."""
    return rows[np.unique(np.linspace(0, len(rows) - 1, min(len(rows), _MOST_ROWS)).round().astype(np.int64))]


def _even(groups: Index) -> Double:
    """[rows] A weight that adds up to one in each group."""
    _, group, counts = np.unique(groups, return_inverse=True, return_counts=True)
    return 1 / counts[group]


def _in_place(answers: Double, found: Index, classes: int) -> Double:
    whole = np.zeros((len(answers), classes))
    whole[:, found] = answers
    return whole


def _scaled(train: Single, weights: Double, test: Single) -> tuple[Double, Double]:
    """Both sides, with the mean and the deviation of the first one. What is missing (NaN) stays at the mean."""
    known = np.isfinite(train)
    share = weights[:, None] * known
    total = np.maximum(share.sum(axis=0), np.finfo(np.float64).tiny)
    filled = np.where(known, train, 0.0)
    mean = (share * filled).sum(axis=0) / total
    spread = np.sqrt((share * (filled - mean) ** 2).sum(axis=0) / total)
    spread = np.where(spread > 1e-9 * np.maximum(np.abs(mean), 1), spread, 1)  # a constant column stays at zero
    one, other = ((np.where(np.isfinite(side), side, mean) - mean) / spread for side in (train, test))
    return one, other
