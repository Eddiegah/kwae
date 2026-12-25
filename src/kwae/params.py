"""The settings, under the names XGBoost uses, so that both can be given the same ones."""

from __future__ import annotations

from dataclasses import dataclass

MAX_BINS = 255  # value bins; with one more for "missing", a bin number fits in a byte


@dataclass(frozen=True)
class Params:
    objective: str = "squared_error"  # or "logistic"
    n_trees: int = 100
    learning_rate: float = 0.3  # eta: how much of each tree's advice is taken
    max_depth: int = 6
    reg_lambda: float = 1.0  # lambda: pulls leaf values towards zero
    gamma: float = 0.0  # what a split must gain to be worth another leaf
    min_child_weight: float = 1.0  # smallest sum of h allowed in a child
    max_bins: int = MAX_BINS

    def __post_init__(self) -> None:
        if self.objective not in ("squared_error", "logistic"):
            raise ValueError(f"unknown objective {self.objective!r}")
        if self.n_trees < 0 or self.max_depth < 0:
            raise ValueError("n_trees and max_depth cannot be negative")
        if not 0 < self.learning_rate <= 1:
            raise ValueError("learning_rate must be above 0 and at most 1")
        if self.reg_lambda < 0 or self.gamma < 0 or self.min_child_weight < 0:
            raise ValueError("reg_lambda, gamma and min_child_weight cannot be negative")
        if not 2 <= self.max_bins <= MAX_BINS:
            raise ValueError(f"max_bins must be between 2 and {MAX_BINS}")
