"""Small files made like the ones that others publish, and what comes out of them."""

import io
import re
from collections.abc import Mapping
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import polars as pl
from numpy.typing import NDArray
from pydantic import JsonValue
from scipy.io import savemat

from neurophm.components import create
from neurophm.config import Choice
from neurophm.contracts.datasets import DatasetSource
from neurophm.datasets._store import Store, StoreWriter

PUBLIC = ("ims", "femto", "xjtu_sy", "hust", "uored", "paderborn_ldm", "cmapss")
# The records of each bearing that the challenge of FEMTO showed, which are the ones in `Test_set`, and the seconds that
# were left according to table 3 of its document, IEEEPHM2012-Challenge-Details.pdf
FEMTO_CUTS = {
    "1_3": (1802, 5730),
    "1_4": (1139, 339),
    "1_5": (2302, 1610),
    "1_6": (2302, 1460),
    "1_7": (1502, 7570),
    "2_3": (1202, 7530),
    "2_4": (612, 1390),
    "2_5": (2002, 3090),
    "2_6": (572, 1290),
    "2_7": (172, 580),
    "3_3": (352, 820),
}
_SPLITS = Path(__file__).parent.parent.parent / "protocol" / "splits.toml"


def named_in_the_splits(dataset: str) -> set[str]:
    """The bearings and trials of a dataset that the protocol names anywhere."""
    return set(re.findall(rf'"({dataset}/[^"]+)"', _SPLITS.read_text()))


def packed(files: Mapping[str, bytes]) -> bytes:
    """A ZIP. It is not compressed, so that a test can damage a letter, and 7-Zip also reads it as if it were a RAR."""
    content = io.BytesIO()
    with ZipFile(content, "w") as archive:
        for name, text in files.items():
            archive.writestr(name, text)
    return content.getvalue()


def text(values: NDArray[np.float64], separator: str) -> bytes:
    """[rows, columns] With three decimals, as almost all of them are."""
    return "".join(separator.join(f"{value:.3f}" for value in row) + "\r\n" for row in values.tolist()).encode()


def matlab(**variables: object) -> bytes:
    content = io.BytesIO()
    savemat(content, variables)
    return content.getvalue()


def converted(dataset: str, originals: Path, folder: Path, **params: JsonValue) -> Store:
    """`dataset` is the name of its module."""
    writer = StoreWriter(dataset.replace("_", "-"), folder)
    create("datasets", Choice(name=dataset, params=params), DatasetSource).convert(originals, writer)
    return writer.close()


def records(store: Store, bearing: str) -> pl.DataFrame:
    """In the order of its life, with `at` to ask for each signal."""
    return store.table.with_row_index("at").filter(pl.col("bearing") == bearing)
