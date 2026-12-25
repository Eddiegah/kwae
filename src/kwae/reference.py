"""The readable version. It follows "XGBoost: A Scalable Tree Boosting System" (Chen and Guestrin, 2016), and
the numbers in brackets are the paper's equations and algorithms. It is slow on purpose: nothing here is
clever, so that it can be checked by eye and then used to check the fast engine.

The whole method:
  1. Start with one answer for everybody.
  2. Ask how wrong each row is and in which direction (g and h).
  3. Grow a small tree that puts rows that are wrong in the same way together.
  4. Move every row a little by the value of its leaf. Go back to 2.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kwae.binning import Binner, Bins, Floats
from kwae.objectives import answer, gradients, starting_score
from kwae.params import Params

Whole = NDArray[np.int64]
Rows = NDArray[np.intp]


def to_whole(values: Floats) -> tuple[Whole, float]:
    """Rounds numbers to whole multiples of a power of two, about 30 bits each. Returns them and that unit.

    Sums of floats depend on the order of adding; sums of whole numbers do not. So any number of threads, in
    any order, ends up with the same histogram, the same split and the same tree.
    """
    largest = float(np.max(np.abs(values))) if len(values) else 0.0
    if largest == 0.0:
        return np.zeros(len(values), dtype=np.int64), 1.0
    unit = 2.0 ** (np.frexp(largest)[1] - 30)
    return np.rint(values / unit).astype(np.int64), float(unit)


@dataclass(frozen=True)
class Split:
    gain: float
    feature: int
    bin: int  # rows in this bin or a lower one go left
    missing_left: bool


@dataclass
class Tree:
    """Nodes as parallel lists. A leaf has feature -1. Children always come after their parent."""

    feature: list[int] = field(default_factory=list)
    bin: list[int] = field(default_factory=list)
    threshold: list[float] = field(default_factory=list)  # x < threshold goes left
    missing_left: list[bool] = field(default_factory=list)
    left: list[int] = field(default_factory=list)
    right: list[int] = field(default_factory=list)
    value: list[float] = field(default_factory=list)  # what a leaf adds to the score
    gain: list[float] = field(default_factory=list)
    cover: list[float] = field(default_factory=list)  # sum of h

    def add(self, value: float, cover: float) -> int:
        self.feature.append(-1)
        self.bin.append(0)
        self.threshold.append(0.0)
        self.missing_left.append(False)
        self.left.append(-1)
        self.right.append(-1)
        self.value.append(value)
        self.gain.append(0.0)
        self.cover.append(cover)
        return len(self.feature) - 1

    def predict_row(self, row: Floats) -> float:
        node = 0
        while self.feature[node] >= 0:
            x = row[self.feature[node]]
            go_left = self.missing_left[node] if np.isnan(x) else x < self.threshold[node]
            node = self.left[node] if go_left else self.right[node]
        return self.value[node]


def score(g: float, h: float, reg_lambda: float) -> float:
    """How much a group of rows can improve if they all move together. [Eq. 6, one leaf]"""
    return g * g / (h + reg_lambda) if h + reg_lambda > 0 else 0.0


def leaf_value(g: float, h: float, reg_lambda: float) -> float:
    """The best move for a group of rows: against the slope, less far when unsure. [Eq. 5]"""
    return -g / (h + reg_lambda) if h + reg_lambda > 0 else 0.0


def best_split(
    bins: Bins, rows: Rows, g: Whole, h: Whole, unit_g: float, unit_h: float, binner: Binner, p: Params
) -> Split | None:
    """Tries every feature, every cut, and both sides for the missing values. [Algorithms 1 and 3]

    Of equally good splits the first one wins: lowest feature, then lowest cut, then missing to the left.
    """
    total_g, total_h = int(g[rows].sum()), int(h[rows].sum())
    unsplit = score(total_g * unit_g, total_h * unit_h, p.reg_lambda)
    best: Split | None = None
    for feature, cuts in enumerate(binner.cuts):
        # The histogram: for each bin, the sum of g and of h over the rows that fall in it.
        size = binner.missing_bin(feature) + 1
        sum_g, sum_h = np.zeros(size, dtype=np.int64), np.zeros(size, dtype=np.int64)
        np.add.at(sum_g, bins[rows, feature], g[rows])
        np.add.at(sum_h, bins[rows, feature], h[rows])
        missing_g, missing_h = int(sum_g[-1]), int(sum_h[-1])
        left_g = left_h = 0
        for b in range(len(cuts)):
            left_g += int(sum_g[b])
            left_h += int(sum_h[b])
            for missing_left in (True, False):
                whole_g = left_g + missing_g if missing_left else left_g
                whole_h = left_h + missing_h if missing_left else left_h
                lg, lh = whole_g * unit_g, whole_h * unit_h
                rg, rh = (total_g - whole_g) * unit_g, (total_h - whole_h) * unit_h
                if lh < p.min_child_weight or rh < p.min_child_weight or lh <= 0 or rh <= 0:
                    continue
                # What two leaves gain over one. [Eq. 7, without its factor 1/2: XGBoost leaves it out too, so
                # gamma means the same here as there]
                gain = score(lg, lh, p.reg_lambda) + score(rg, rh, p.reg_lambda) - unsplit
                if gain > (best.gain if best else p.gamma):
                    best = Split(gain, feature, b, missing_left)
    return best


def grow(bins: Bins, g: Floats, h: Floats, binner: Binner, p: Params) -> tuple[Tree, Floats]:
    """One tree, level by level. Also returns the move it makes for every training row."""
    whole_g, unit_g = to_whole(g)
    whole_h, unit_h = to_whole(h)
    tree, move = Tree(), np.zeros(len(g))

    def new_node(rows: Rows) -> int:
        sum_g, sum_h = int(whole_g[rows].sum()) * unit_g, int(whole_h[rows].sum()) * unit_h
        node = tree.add(p.learning_rate * leaf_value(sum_g, sum_h, p.reg_lambda), sum_h)
        move[rows] = tree.value[node]
        return node

    everybody: Rows = np.arange(len(g))
    level = [(new_node(everybody), everybody)]
    for _ in range(p.max_depth):
        below: list[tuple[int, Rows]] = []
        for node, rows in level:
            split = best_split(bins, rows, whole_g, whole_h, unit_g, unit_h, binner, p)
            if split is None:
                continue
            mine = bins[rows, split.feature]
            missing = mine == binner.missing_bin(split.feature)
            go_left = np.where(missing, split.missing_left, mine <= split.bin)
            tree.feature[node], tree.bin[node], tree.gain[node] = split.feature, split.bin, split.gain
            tree.threshold[node] = float(binner.cuts[split.feature][split.bin])
            tree.missing_left[node] = split.missing_left
            tree.left[node] = new_node(rows[go_left])
            below.append((tree.left[node], rows[go_left]))
            tree.right[node] = new_node(rows[~go_left])
            below.append((tree.right[node], rows[~go_left]))
        level = below
    return tree, move


class ReferenceBooster:
    """Trains and predicts with plain Python and NumPy."""

    def __init__(self, params: Params | None = None) -> None:
        self.params = params or Params()
        self.trees: list[Tree] = []
        self.start = 0.0

    def fit(self, x: ArrayLike, y: ArrayLike) -> ReferenceBooster:
        data, target = _table(x), np.asarray(y, dtype=np.float64)
        if target.shape != (len(data),) or not len(data):
            raise ValueError("x needs at least one row and y one number per row")
        if not np.all(np.isfinite(target)):
            raise ValueError("y contains missing or infinite values")
        p = self.params
        self.n_features = data.shape[1]
        self.trees, self.start = [], starting_score(p.objective, target)
        binner = Binner(data, p.max_bins)
        bins = binner.transform(data)
        current = np.full(len(data), self.start)
        for _ in range(p.n_trees):
            g, h = gradients(p.objective, target, current)
            tree, move = grow(bins, g, h, binner, p)
            self.trees.append(tree)
            current = current + move
        return self

    def predict_score(self, x: ArrayLike) -> Floats:
        data = _table(x)
        if data.shape[1] != self.n_features:
            raise ValueError(f"trained on {self.n_features} features, got {data.shape[1]}")
        out = np.full(len(data), self.start)
        for tree in self.trees:
            out += np.array([tree.predict_row(row) for row in data])
        return out

    def predict(self, x: ArrayLike) -> Floats:
        """The predicted value, or for logistic the probability of class 1."""
        return answer(self.params.objective, self.predict_score(x))


def _table(x: ArrayLike) -> Floats:
    data = np.asarray(x, dtype=np.float64)
    if data.ndim != 2:
        raise ValueError("x must be a table: rows by features")
    if np.any(np.isinf(data)):
        raise ValueError("x contains infinite values")
    return data
