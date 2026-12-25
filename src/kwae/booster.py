"""The fast engine, with the same results as reference.ReferenceBooster to the last bit."""

from __future__ import annotations

import os
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kwae import _engine, checks
from kwae.objectives import starting_score
from kwae.params import Params
from kwae.reference import Tree

Floats = NDArray[np.float64]


class Booster:
    """Gradient boosted trees. The number of threads changes the speed and nothing else."""

    def __init__(self, params: Params | None = None, n_threads: int | None = None) -> None:
        self.params = params or Params()
        self.n_threads = n_threads or os.cpu_count() or 1
        if self.n_threads < 1:
            raise ValueError("n_threads must be at least 1")
        self.start = 0.0
        self.n_features = 0
        self.seconds: dict[str, float] = {}  # where the last training spent its time
        self._forest: dict[str, NDArray[Any]] = {}

    def fit(self, x: ArrayLike, y: ArrayLike) -> Booster:
        data = checks.table(x)
        target = checks.targets(y, len(data))
        p = self.params
        self.start, self.n_features = starting_score(p.objective, target), data.shape[1]
        self._forest, self.seconds = _engine.train(
            data,
            target,
            self.start,
            p.objective == "logistic",
            p.n_trees,
            p.learning_rate,
            p.max_depth,
            p.reg_lambda,
            p.gamma,
            p.min_child_weight,
            p.max_bins,
            self.n_threads,
        )
        return self

    def predict_score(self, x: ArrayLike) -> Floats:
        if not self._forest:
            raise ValueError("call fit first")
        data = checks.table(x)
        if data.shape[1] != self.n_features:
            raise ValueError(f"trained on {self.n_features} features, got {data.shape[1]}")
        f = self._forest
        return _engine.predict(
            data,
            self.start,
            f["first"],
            f["feature"],
            f["threshold"],
            f["missing_left"],
            f["left"],
            f["value"],
            self.n_threads,
        )

    def predict(self, x: ArrayLike) -> Floats:
        """The predicted value, or for logistic the probability of class 1."""
        score = self.predict_score(x)
        return score if self.params.objective == "squared_error" else _engine.sigmoid(score)

    @property
    def trees(self) -> list[Tree]:
        """The trees in the form the reference engine uses, to look at or to compare."""
        f = self._forest
        names = ["feature", "bin", "threshold", "missing_left", "left", "right", "value", "gain", "cover"]
        out = []
        for a, b in zip(f["first"][:-1], f["first"][1:]):
            lists = {name: f[name][a:b].tolist() for name in names}
            lists["missing_left"] = [bool(side) for side in lists["missing_left"]]
            out.append(Tree(**lists))
        return out
