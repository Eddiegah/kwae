"""What both engines ask of their input."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray


def table(x: ArrayLike) -> NDArray[Any]:
    """Rows by features, as float32 or float64. Nothing is copied if it already is."""
    data = np.asarray(x)
    if data.dtype not in (np.float32, np.float64):
        data = data.astype(np.float64)
    if data.ndim != 2:
        raise ValueError("x must be a table: rows by features")
    if data.size and np.isinf([np.nanmin(data, initial=0), np.nanmax(data, initial=0)]).any():
        raise ValueError("x contains infinite values")
    return data


def targets(y: ArrayLike, rows: int) -> NDArray[np.float64]:
    target = np.ascontiguousarray(y, dtype=np.float64)
    if target.shape != (rows,) or not rows:
        raise ValueError("x needs at least one row and y one number per row")
    if not np.all(np.isfinite(target)):
        raise ValueError("y contains missing or infinite values")
    if np.max(np.abs(target)) > 1e100:
        raise ValueError("y is too large: its squares must fit in a float")
    return target
