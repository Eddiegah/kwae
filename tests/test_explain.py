"""Explanations against two judges: the definition of a Shapley value, and XGBoost."""

import math
from dataclasses import replace
from itertools import combinations

import numpy as np
import pytest
import xgboost as xgb
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays
from test_reference import both, made_up

from kwae import Booster, Params
from kwae.storage import TYPES, Model, what_is_wrong


def guess(tree, row, known, node=0):
    """What a tree says when only some features are known: an unknown one sends the row both ways, by cover."""
    j = tree.feature[node]
    if j < 0:
        return tree.value[node]
    left, right = tree.left[node], tree.right[node]
    if j in known:
        go_left = tree.missing_left[node] if math.isnan(row[j]) else row[j] < tree.threshold[node]
        return guess(tree, row, known, left if go_left else right)
    a, b = tree.cover[left], tree.cover[right]
    return (a * guess(tree, row, known, left) + b * guess(tree, row, known, right)) / (a + b)


def by_definition(model, row):
    """The average of what a feature adds, over every order in which the features can become known."""
    n = len(row)
    out = np.zeros(n)
    for j in range(n):
        others = [k for k in range(n) if k != j]
        for size in range(n):
            share = math.factorial(size) * math.factorial(n - size - 1) / math.factorial(n)
            for known in combinations(others, size):
                for tree in model.trees:
                    out[j] += share * (guess(tree, row, {*known, j}) - guess(tree, row, set(known)))
    return out


cells = st.one_of(st.integers(-3, 3).map(float), st.just(math.nan))
tables = st.integers(2, 40).flatmap(
    lambda n: st.tuples(arrays(np.float64, (n, 4), elements=cells), arrays(np.float64, n, elements=st.floats(-50, 50)))
)


@settings(max_examples=150, deadline=None)
@given(tables, st.integers(1, 7), st.integers(1, 3))
def test_the_definition(table, depth, threads):
    x, y = table
    model = Booster(Params(n_trees=2, max_depth=depth, reg_lambda=0.5), threads).fit(x, y)
    values = model.explain(x[:3]).values
    for row, found in zip(x[:3], values):
        assert np.allclose(found, by_definition(model, row), atol=1e-8)


def test_everything_adds_up():
    rng = np.random.default_rng(9)
    x = rng.normal(size=(20_000, 6)).astype(np.float32)
    x[rng.random(x.shape) < 0.1] = np.nan
    y = (np.nan_to_num(x[:, 0] - x[:, 1] * x[:, 2]) + rng.normal(size=len(x)) > 0).astype(float)
    x[:, 5] = 7  # a feature that says nothing gets nothing
    model = Booster(Params("logistic", n_trees=30, max_depth=8)).fit(x, y)
    average, values = model.explain(x)
    assert np.allclose(average + values.sum(axis=1), model.predict_score(x), atol=1e-9)
    assert np.all(values[:, 5] == 0) and values.shape == x.shape
    assert np.array_equal(values, Booster.explain(model, x.astype(float)).values)


def with_trees_of(theirs, model):
    """Our model with the trees of XGBoost in it."""
    frame, forest = theirs.trees_to_dataframe(), {name: [] for name in TYPES}
    for _, tree in frame.groupby("Tree"):
        forest["first"].append(len(forest["feature"]))
        for row in tree.sort_values("Node").itertuples():
            leaf = row.Feature == "Leaf"
            left, right = (-1, -1) if leaf else (int(row.Yes.split("-")[1]), int(row.No.split("-")[1]))
            forest["feature"].append(-1 if leaf else int(row.Feature[1:]))
            forest["bin"].append(0)
            forest["threshold"].append(0.0 if leaf else float(np.float32(row.Split)))
            forest["missing_left"].append(not leaf and row.Missing == row.Yes)
            forest["left"].append(left)
            forest["right"].append(right)
            forest["value"].append(row.Gain if leaf else 0.0)
            forest["gain"].append(0.0 if leaf else row.Gain)
            forest["cover"].append(row.Cover)
    forest["first"].append(len(forest["feature"]))
    model._forest = {name: np.array(forest[name], dtype=kind) for name, kind in TYPES.items()}
    model.params = replace(model.params, n_trees=len(forest["first"]) - 1)
    assert what_is_wrong(Model(model.params, model.start, model.n_features, model._forest)) is None
    return model


@pytest.mark.parametrize("missing", [0.0, 0.2])
@pytest.mark.parametrize("objective", ["squared_error", "logistic"])
def test_the_same_as_xgboost(objective, missing):
    """Both explain the trees of XGBoost. With our own trees the answers differ a little when values are missing: an
    explanation also looks into branches the row never entered, where cuts may lie elsewhere between two values.
    """
    x, y = made_up(objective, missing, 0)
    x = x.astype(np.float32)
    reference, theirs = both(x, y, objective, "hist", depth=6)
    model = with_trees_of(theirs, Booster(reference.params).fit(x, y))
    contributions = theirs.predict(xgb.DMatrix(x), pred_contribs=True)
    ours = model.explain(x)
    assert np.allclose(model.predict_score(x), theirs.predict(xgb.DMatrix(x), output_margin=True), atol=1e-5)
    assert np.allclose(ours.values, contributions[:, :-1], atol=2e-5)
    assert np.allclose(ours.average, contributions[:, -1], atol=2e-5)


def test_nothing_to_explain():
    model = Booster(Params(n_trees=0)).fit([[1.0], [2.0]], [3, 5])
    assert model.explain([[1.0]]).average == 4 and model.explain([[1.0]]).values.tolist() == [[0.0]]
    with pytest.raises(ValueError):
        Booster().explain([[1.0]])
