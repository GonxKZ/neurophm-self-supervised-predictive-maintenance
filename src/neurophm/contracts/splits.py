"""Splits are lists of bearings, never seeds. `protocol/splits.toml` follows this model."""

from collections.abc import Iterator
from typing import Annotated, Self

from pydantic import Field, model_validator

from neurophm.config import Strict
from neurophm.contracts.faults import check_disjoint

type Bearing = Annotated[str, Field(pattern=r"^[a-z0-9-]+/[A-Za-z0-9_-]+$")]  # "xjtu-sy/1_1"; "ims/3" is a whole trial
type Fraction = Annotated[float, Field(gt=0, lt=1)]


class Fold(Strict):
    """One train/validation/test split of whole bearings."""

    name: str
    train: tuple[Bearing, ...]
    validation: tuple[Bearing, ...]
    test: tuple[Bearing, ...]
    adaptation: tuple[Bearing, ...] = ()  # when train and test are different machines: bearings of the second one
    label_orders: tuple[tuple[Bearing, ...], ...] = ()  # with k labels, the first k of each order are the labelled ones

    @model_validator(mode="after")
    def _whole_bearings(self) -> Self:
        check_disjoint(self.train, self.validation, self.adaptation, self.test)
        for order in self.label_orders:
            if sorted(order) != sorted(self.adaptation or self.train):
                raise ValueError(
                    f"{self.name}: a label order is not a permutation of the bearings that may be labelled"
                )
        return self


class Pretraining(Strict):
    train: tuple[Bearing, ...]
    validation: tuple[Bearing, ...]
    never: tuple[Bearing, ...]
    weights: dict[str, Fraction]  # share of the batch taken from each dataset

    @model_validator(mode="after")
    def _never_seen(self) -> Self:
        check_disjoint(self.train, self.validation, self.never)
        return self


class Splits(Strict):
    version: Annotated[int, Field(ge=1)]
    pretraining: Pretraining
    tasks: dict[str, tuple[Fold, ...]]
    cuts: dict[Bearing, Fraction]  # where an unlabelled bearing is stopped, as a fraction of its life

    @model_validator(mode="after")
    def _scored_bearings_are_unseen(self) -> Self:
        used = {*self.pretraining.train, *self.pretraining.validation}
        for fold in self.folds():
            seen = used.intersection(fold.test)
            if seen:
                raise ValueError(f"{fold.name} scores bearings used for pretraining: {sorted(seen)}")
        return self

    def folds(self) -> Iterator[Fold]:
        for folds in self.tasks.values():
            yield from folds
