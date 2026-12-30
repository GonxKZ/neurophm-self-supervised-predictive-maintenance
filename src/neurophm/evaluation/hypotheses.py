"""The ten hypotheses: what each one reads from measures.csv, what it does with it and when it holds.

This file was written before any network was measured, and it is frozen: whoever changes it has to write why in
protocol/deviations/, and which results it touches. protocol/PROTOCOL.md says the same in words.

A quantity passes if its whole 95 % interval is above its threshold, and fails if none of it is. A hypothesis holds if
all of its quantities pass and its corrected p is below 0.05, is refuted as soon as one of them fails, and is
inconclusive otherwise.
"""

from collections.abc import Callable, Iterable, Sequence
from typing import Literal, NamedTuple

import numpy as np

from neurophm.contracts.runs import Measure
from neurophm.contracts.splits import Splits
from neurophm.evaluation.results import Missing, Query, Results, Values, benches, same_instants
from neurophm.evaluation.statistics import (
    Effect,
    compare,
    draws,
    effect,
    holm,
    percentiles,
    share_interval,
    signed_rank,
)

LEAST_INSTANTS = 3  # after the alarm: a bearing with fewer gave no warning, and its error says nothing
LIFE = ("xjtu-life", "femto-life")
TRANSFER = ("xjtu-to-femto", "femto-to-xjtu")
PRETRAINED, TRAINED, FIXED = (0, 1, 2, 3, 4), (0, 1, 2), (0,)  # the seeds; the last one, of what has no randomness

type Outcome = Literal["holds", "refuted", "inconclusive", "incomplete", "no data"]
type Unit = Literal["share", "points", "minutes"]


class Quantity(NamedTuple):
    """One of the things that a hypothesis states, written so that more is always better for it."""

    what: str  # in Spanish, as the page shows it
    unit: Unit
    value: float
    low: float
    high: float
    threshold: float
    p: float | None  # None if it can refute the hypothesis and never confirm it
    bearings: int

    @property
    def passes(self) -> bool:
        return self.low > self.threshold

    @property
    def fails(self) -> bool:
        return self.high <= self.threshold


type Answer = tuple[Quantity, ...] | Missing


class Verdict(NamedTuple):
    name: str
    statement: str
    expected: str  # before seeing anything
    outcome: Outcome
    quantities: tuple[Quantity, ...] = ()
    p: float | None = None  # corrected
    missing: str = ""  # what has not been measured, when something has


def decide(measures: Iterable[Measure], splits: Splits) -> list[Verdict]:
    """The ten, in order. Until all of them have a p, each one is multiplied by ten: Holm can do nothing worse."""
    results = Results(measures, splits)
    answers = [hypothesis.ask(results) for hypothesis in HYPOTHESES]
    known = [_largest(answer) for answer in answers if not isinstance(answer, Missing)]
    corrected = iter(holm(known) if len(known) == len(answers) else [min(1.0, len(answers) * p) for p in known])
    verdicts: list[Verdict] = []
    for (name, statement, expected, _), answer in zip(HYPOTHESES, answers, strict=True):
        if not isinstance(answer, Missing):
            p = next(corrected)
            verdicts.append(Verdict(name, statement, expected, _outcome(answer, p), answer, p))
        elif answer.started:
            verdicts.append(Verdict(name, statement, expected, "incomplete", missing=answer.text()))
        else:
            verdicts.append(Verdict(name, statement, expected, "no data"))
    return verdicts


def _largest(quantities: Sequence[Quantity]) -> float:
    return max(quantity.p for quantity in quantities if quantity.p is not None)


def _outcome(quantities: Sequence[Quantity], p: float) -> Outcome:
    if any(quantity.fails for quantity in quantities):
        return "refuted"
    passed = all(quantity.passes for quantity in quantities if quantity.p is not None)
    return "holds" if passed and p < 0.05 else "inconclusive"


# --- What each one does with what it reads


def _read(results: Results, query: Query, *metrics: str) -> list[Values] | Missing:
    """Several metrics of one method: the metric of the query is only the first of them."""
    found: list[Values] = []
    for metric in (query.metric, *metrics):
        values = results.find(query._replace(metric=metric))
        if isinstance(values, Missing):
            return values
        found.append(values)
    return found


def _both(results: Results, one: Query, other: Query, *metrics: str) -> list[tuple[Values, Values]] | Missing:
    """The same metrics of two methods, in the same bearings and at the same instants of each one."""
    mine, theirs = _read(results, one, *metrics), _read(results, other, *metrics)
    if isinstance(mine, Missing):
        return mine.and_also(theirs) if isinstance(theirs, Missing) else mine._replace(started=True)
    if isinstance(theirs, Missing):
        return theirs._replace(started=True)
    pairs = list(zip(mine, theirs, strict=True))
    for pair in pairs:
        same_instants(pair[0].scored, pair[1].scored, f"{one.method} and {other.method}")
    return pairs


def _quantity(what: str, unit: Unit, found: Effect, threshold: float) -> Quantity:
    return Quantity(what, unit, found.value, found.low, found.high, threshold, found.p, found.bearings)


def _less_error(method: Query, reference: Query, *, added: bool = False) -> Callable[[Results], Answer]:
    """`method` takes away at least a tenth of the error of `reference`, in the bearings that gave a warning.

    With `added` the same thing is told from the other side, as what `reference` adds to the error of `method`: to
    take away one part of eleven is to add one of ten.
    """

    def ask(results: Results) -> Answer:
        found = _both(results, method, reference)
        if isinstance(found, Missing):
            return found
        ((errors, theirs),) = found
        warned = errors.enough(LEAST_INSTANTS)
        bench = benches(errors.bearings)[warned]
        threshold = 1 / 11 if added else 1 / 10
        less = compare(errors.means()[warned], theirs.means()[warned], bench, threshold=threshold)
        if not added:
            return (_quantity("error que quita", "share", less, threshold),)
        value, low, high = (removed / (1 - removed) for removed in (less.value, less.low, less.high))
        return (Quantity("error que añade", "share", value, low, high, 1 / 10, less.p, less.bearings),)

    return ask


def _probes(one: Query, other: Query, told: tuple[str, str], *, margin: float = 0.0) -> Callable[[Results], Answer]:
    """`one` tells the bearings apart better than `other`, and its wear worse, or better by less than `margin`."""

    def ask(results: Results) -> Answer:
        found = _both(results, one, other, "state_auroc")
        if isinstance(found, Missing):
            return found
        (named, less_named), (worn, better_worn) = found
        bench = benches(named.bearings)
        identity = effect(named.means() - less_named.means(), bench)
        state = effect(better_worn.means() - worn.means(), bench, threshold=-margin)
        return _quantity(told[0], "points", identity, 0.0), _quantity(told[1], "points", state, -margin)

    return ask


def _bound(results: Results) -> Answer:
    ensemble = Query("masked_autoencoder_ensemble", "usable_life", LIFE, "all")
    found = _read(results, ensemble, "bound_broken")
    if isinstance(found, Missing):
        return found
    usable, broken = (values.means() for values in found)
    at_stake = np.isfinite(broken)  # the others never had half an hour left, so there was nothing to promise
    quantities: list[Quantity] = []
    for bench, name in (("xjtu-sy", "vida aprovechada en XJTU-SY"), ("femto", "vida aprovechada en FEMTO")):
        own = usable[at_stake & [bearing.startswith(f"{bench}/") for bearing in found[0].bearings]]
        # In FEMTO there are five: the signed-rank test cannot go below 1/32, which is not enough for ten hypotheses
        share = effect(own, np.zeros(len(own), dtype=np.int64), threshold=1 / 3, test="student")
        quantities.append(_quantity(name, "share", share, 1 / 3))
    total, kept = int(at_stake.sum()), float((1 - broken[at_stake]).sum())
    low, high = share_interval(kept, total)
    held = Quantity("rodamientos en los que se cumple", "share", kept / total, low, high, 0.8, None, total)
    return (*quantities, held)


def _earlier(results: Results) -> Answer:
    forecast = Query("latent_forecast", "lead_minutes", LIFE, seeds=PRETRAINED)
    found = _both(results, forecast, Query("tuned_rms", "lead_minutes", LIFE, seeds=FIXED), "episodes")
    if isinstance(found, Missing):
        return found
    (lead, their_lead), (false, their_false) = found
    gain = effect(lead.means() - their_lead.means(), benches(lead.bearings))
    # A detector that is always on would warn before any other, and that is not with the same false alarms
    theirs, total = float(their_false.means().sum()), float((false.means() + their_false.means()).sum())
    low, high = share_interval(theirs, total)
    share = theirs / total if total else 0.5
    guard = Quantity("falsas alarmas que son del RMS", "share", share, low, high, 0.5, None, gain.bearings)
    return _quantity("adelanto sobre el RMS", "minutes", gain, 0.0), guard


def _order(results: Results) -> Answer:
    trees = Query("survival_trees", "ordered_age", LIFE, "all", "rows=before_alarm")
    found = _read(results, trees, "pairs_age")
    if isinstance(found, Missing):
        return found
    ordered, pairs = (np.nan_to_num(values.means()) for values in found)  # a bearing may be in no pair
    if not pairs.any():
        raise ValueError("survival_trees says nothing before the alarm, so there is no pair to order")
    chosen = draws(benches(found[0].bearings), seed=0)
    low, high = percentiles(ordered[chosen].sum(axis=1) / pairs[chosen].sum(axis=1))
    value, p = float(ordered.sum() / pairs.sum()), signed_rank(ordered - 0.6 * pairs)
    return (Quantity("parejas bien ordenadas", "share", value, low, high, 0.6, p, int((pairs > 0).sum())),)


class Hypothesis(NamedTuple):
    name: str
    statement: str
    expected: str
    ask: Callable[[Results], Answer]


HYPOTHESES = (
    Hypothesis(
        "H1",
        "Si no se resta el arranque, la predicción de representaciones guarda qué rodamiento es mejor que cuánto se "
        "ha gastado",
        "que se cumpla",
        _probes(
            Query("latent_forecast", "identity", ("xjtu-life/group-1", "femto-life"), 0, "start=kept", PRETRAINED),
            Query("inputs", "identity", ("xjtu-life/group-1", "femto-life"), 0, "start=kept", FIXED),
            ("identidad que gana", "desgaste que pierde"),
        ),
    ),
    Hypothesis(
        "H2",
        "La predicción de representaciones quita al menos un 10 % del error al autoencoder con máscara, con la misma "
        "red",
        "que se refute",
        _less_error(
            Query("latent_forecast", "mae_256", LIFE, 2, seeds=TRAINED),
            Query("masked_autoencoder", "mae_256", LIFE, 2, seeds=TRAINED),
        ),
    ),
    Hypothesis(
        "H3",
        "Preentrenar quita al menos un 10 % del error cuando hay dos rodamientos etiquetados",
        "que se cumpla con poca ventaja",
        _less_error(
            Query("masked_autoencoder", "mae_256", LIFE, 2, seeds=TRAINED),
            Query("scratch", "mae_256", LIFE, 2, seeds=TRAINED),
        ),
    ),
    Hypothesis(
        "H4",
        "Con los nueve etiquetados (seis en FEMTO), una red quita al menos un 10 % del error a la recta con el RMS",
        "que ninguna lo consiga",
        _less_error(
            Query("chosen_network", "mae_256", LIFE, "all", seeds=TRAINED),
            Query("rms_line", "mae_256", LIFE, "all", seeds=FIXED),
        ),
    ),
    Hypothesis(
        "H5",
        "Quitar el nivel de vibración de la entrada empeora la vida restante al menos un 10 %",
        "que se cumpla",
        _less_error(
            Query("scratch", "mae_256", LIFE, "all", seeds=TRAINED),
            Query("scratch", "mae_256", LIFE, "all", "without=level", TRAINED),
            added=True,
        ),
    ),
    Hypothesis(
        "H6",
        "Restar la media de cada rodamiento antes de SIGReg quita identidad y conserva el desgaste",
        "no lo sabemos",
        _probes(
            Query("latent_forecast", "identity", LIFE, seeds=PRETRAINED),
            Query("latent_forecast_centred", "identity", LIFE, seeds=PRETRAINED),
            ("identidad que quita", "cambio en el desgaste"),
            margin=0.05,
        ),
    ),
    Hypothesis(
        "H7",
        "La cota inferior de la red preentrenada deja aprovechar al menos un tercio de la vida restante en los dos "
        "bancos, y se cumple en el 80 % de los rodamientos nuevos mientras quedan 30 minutos o más",
        "que falle la primera parte en FEMTO",
        _bound,
    ),
    Hypothesis(
        "H8",
        "El error al predecir la representación avisa antes que el RMS con las mismas falsas alarmas",
        "no lo sabemos",
        _earlier,
    ),
    Hypothesis(
        "H9",
        "Lo aprendido en un banco quita al menos un 10 % del error en el otro",
        "que no sea concluyente",
        _less_error(
            Query("masked_autoencoder", "mae_256", TRANSFER, 2, seeds=TRAINED),
            Query("scratch", "mae_256", TRANSFER, 2, "source=none", TRAINED),
        ),
    ),
    Hypothesis(
        "H10",
        "Antes de la alarma, los árboles de supervivencia ordenan qué rodamiento durará más",
        "que se refute",
        _order,
    ),
)
