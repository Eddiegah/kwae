"""Turns every feature into at most 255 ordered bins, so that a split is a choice between a few hundred
places instead of a few million.

A cut c sends x to the left when x < c. The bin of x is the number of cuts at or below x.
The last cut is infinity: every value is to its left, so it asks only whether there is a value at all.
Missing values get a bin of their own, one past the last.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

Floats = NDArray[np.float64]
Bins = NDArray[np.uint8]


def _between(low: Floats, high: Floats) -> Floats:
    """A number c with low < c <= high, halfway where float64 has a halfway."""
    middle = low + (high - low) / 2
    return np.where((middle > low) & (middle <= high), middle, high)


def find_cuts(column: Floats, max_bins: int) -> Floats:
    """With few different values, a cut between every two neighbours. With many, bins of about equal size."""
    values, counts = np.unique(column[~np.isnan(column)], return_counts=True)
    if len(values) < 2:
        return np.array([np.inf])
    if len(values) <= max_bins:
        last = np.arange(len(values) - 1)
    else:
        # Bin k ends at the first value by which (k + 1) / max_bins of the rows have been seen. A very common
        # value can fill several bins by itself; then there are simply fewer cuts.
        seen = np.cumsum(counts)
        wanted = np.arange(1, max_bins) * int(seen[-1])  # compared as whole numbers, so nothing is rounded
        last = np.unique(np.searchsorted(seen * max_bins, wanted, side="left"))
        last = last[last < len(values) - 1]
    return np.append(_between(values[last], values[last + 1]), np.inf)


class Binner:
    """The cuts of every feature, learned from the training rows only."""

    def __init__(self, x: Floats, max_bins: int) -> None:
        self.cuts = [find_cuts(x[:, j], max_bins) for j in range(x.shape[1])]

    def missing_bin(self, feature: int) -> int:
        return len(self.cuts[feature])

    def transform(self, x: Floats) -> Bins:
        out = np.empty(x.shape, dtype=np.uint8, order="F")
        for j, cuts in enumerate(self.cuts):
            out[:, j] = np.where(
                np.isnan(x[:, j]), self.missing_bin(j), np.searchsorted(cuts, x[:, j], side="right")
            )
        return out
