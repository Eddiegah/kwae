"""The fast engine, with the same results as reference.ReferenceBooster to the last bit."""

from __future__ import annotations

import os
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kwae import _engine, checks, storage
from kwae.objectives import starting_score
from kwae.params import Params
from kwae.reference import Tree

Floats = NDArray[np.float64]


class Explanation(NamedTuple):
    """`average` plus the sum of a row of `values` is the score of that row. For logistic, scores are log-odds."""

    average: float
    values: Floats  # rows by features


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

    def _rows(self, x: ArrayLike) -> NDArray[Any]:
        if not self._forest:
            raise ValueError("call fit first")
        data = checks.table(x)
        if data.shape[1] != self.n_features:
            raise ValueError(f"trained on {self.n_features} features, got {data.shape[1]}")
        return data

    def predict_score(self, x: ArrayLike) -> Floats:
        return _engine.predict(self._rows(x), self._forest, self.start, self.n_threads)

    def predict(self, x: ArrayLike) -> Floats:
        """The predicted value, or for logistic the probability of class 1."""
        score = self.predict_score(x)
        return score if self.params.objective == "squared_error" else _engine.sigmoid(score)

    def explain(self, x: ArrayLike) -> Explanation:
        """Why these predictions? For every row, how far each feature moved its score away from the average."""
        data = self._rows(x)
        values = _engine.explain(data, self._forest, self.n_threads).reshape(data.shape)
        return Explanation(self._average(), values)

    def _average(self) -> float:
        """The mean score over the training rows, each counted by its h."""
        f = self._forest
        average = self.start
        for a, b in zip(f["first"][:-1], f["first"][1:]):
            leaf = f["feature"][a:b] < 0
            average += float(np.sum(f["value"][a:b][leaf] * f["cover"][a:b][leaf]) / f["cover"][a])
        return average

    def save(self, path: str | os.PathLike[str]) -> None:
        """Writes the model to one file. It holds numbers only, no code, so opening one from a stranger is safe."""
        if not self._forest:
            raise ValueError("call fit first")
        storage.save(path, storage.Model(self.params, self.start, self.n_features, self._forest))

    @classmethod
    def load(cls, path: str | os.PathLike[str], n_threads: int | None = None) -> Booster:
        """Opens a saved model, or raises ValueError if the file is damaged."""
        model = storage.load(path)
        out = cls(model.params, n_threads)
        out.start, out.n_features, out._forest = model.start, model.n_features, model.forest
        return out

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
