"""Array types. Shapes are written in the docstrings as [rows, columns]."""

import numpy as np
from numpy.typing import NDArray

type Single = NDArray[np.float32]
type Double = NDArray[np.float64]
type Flags = NDArray[np.bool_]
type Index = NDArray[np.int64]
