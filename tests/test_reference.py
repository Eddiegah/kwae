"""The readable engine against three judges: a hand calculation, every possible split, and XGBoost."""

import math
from fractions import Fraction

import numpy as np
import pytest
import xgboost as xgb
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from kwae import Params, ReferenceBooster
from kwae.binning import Binner


def test_by_hand():
    # Hours of study and exam marks. The mean is 60, so g = 60 - y = 20, 10, -10, -20 and every h is 1.
    # Cut between 2 and 3: left G = 30, H = 2; right G = -30, H = 2; everybody G = 0.
    # Gain = 30^2 / 3 + 30^2 / 3 - 0 = 600. Leaves: -30 / 3 = -10 and +10, taken half: -5 and +5.
    model = ReferenceBooster(Params(n_trees=1, max_depth=1, learning_rate=0.5)).fit(
        [[1], [2], [3], [4]], [40, 50, 70, 80]
    )
    tree = model.trees[0]
    assert model.start == 60 and tree.threshold[0] == 2.5 and tree.gain[0] == 600
    assert tree.value[1:] == [-5, 5] and model.predict([[1.5], [9]]).tolist() == [55, 65]


# ---- every possible split, with exact fractions ----

small = st.integers(-3, 3)
tables = st.integers(2, 14).flatmap(
    lambda n: st.tuples(
        arrays(np.float64, (n, 2), elements=st.one_of(small.map(float), st.just(math.nan))),
        arrays(np.float64, n, elements=small.map(float)),
    )
)


def every_gain(x, g, lam, least):
    """All ways to cut these rows in two, tried directly on the values, without bins or running sums."""
    total = Fraction(sum(g)) ** 2 / (len(g) + lam)
    for j in range(x.shape[1]):
        values = sorted({v for v in x[:, j] if not math.isnan(v)})
        for v in [*values[1:], math.inf]:  # the last one: is there a value at all?
            for missing_left in (True, False):
                left = [missing_left if math.isnan(a) else a < v for a in x[:, j]]
                n = sum(left)
                if n >= max(least, 1) and len(g) - n >= max(least, 1):
                    gl = sum(a for a, side in zip(g, left) if side)
                    yield gl**2 / (n + lam) + (sum(g) - gl) ** 2 / (len(g) - n + lam) - total


@settings(max_examples=400, deadline=None)
@given(tables, st.integers(0, 3), st.integers(1, 3))
def test_no_better_split_exists(table, lam, least):
    x, y = table
    model = ReferenceBooster(
        Params(n_trees=1, max_depth=3, reg_lambda=lam, min_child_weight=least, learning_rate=1)
    ).fit(x, y)
    tree, mean = model.trees[0], sum(Fraction(v) for v in y) / len(y)

    def visit(node, rows):
        g = [mean - Fraction(y[i]) for i in rows]
        assert math.isclose(tree.value[node], -sum(g) / (len(g) + lam), abs_tol=1e-7)
        depth_left[node] = depth_left.get(node, 3)
        best = max(every_gain(x[rows], g, lam, least), default=Fraction(0))
        if tree.feature[node] < 0:
            assert depth_left[node] == 0 or best <= 1e-7
            return
        assert math.isclose(tree.gain[node], best, rel_tol=1e-6, abs_tol=1e-7)
        column = x[rows, tree.feature[node]]
        left = np.where(np.isnan(column), tree.missing_left[node], column < tree.threshold[node])
        for child, side in ((tree.left[node], left), (tree.right[node], ~left)):
            depth_left[child] = depth_left[node] - 1
            visit(child, rows[side])

    depth_left: dict[int, int] = {}
    visit(0, np.arange(len(y)))


# ---- XGBoost ----


def made_up(objective, missing, seed):
    """250 rows, so at most 250 different values: every value has its own bin, and binning loses nothing."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(250, 5)).round(3)
    signal = 2 * x[:, 0] - x[:, 1] ** 2 + x[:, 2] * x[:, 3] + rng.normal(size=250) * 0.5
    y = signal if objective == "squared_error" else (signal > np.median(signal)).astype(float)
    x[rng.random(x.shape) < missing] = np.nan
    return x, y


def both(x, y, objective, method, trees=8, depth=4, lam=1.0, gamma=0.0, least=1.0, rate=0.3):
    ours = ReferenceBooster(Params(objective, trees, rate, depth, lam, gamma, least)).fit(x, y)
    settings = {
        "objective": {"squared_error": "reg:squarederror", "logistic": "binary:logistic"}[objective],
        "base_score": ours.start if objective == "squared_error" else 1 / (1 + math.exp(-ours.start)),
        "eta": rate,
        "max_depth": depth,
        "lambda": lam,
        "gamma": gamma,
        "min_child_weight": least,
        "tree_method": method,
        "max_bin": 256,
        "nthread": 1,
    }
    return ours, xgb.train(settings, xgb.DMatrix(x, y), trees)


def goes_left(column, threshold, missing_left):
    return np.where(np.isnan(column), missing_left, column < threshold)


def compare(tree, frame, node, name, x, rows):
    """Walks down both trees together. True if they are the same, False if they part at an exact tie.

    Cuts may lie at different places between two values, so what is compared is where the rows go.
    """
    row = frame.loc[name]
    if row.Feature == "Leaf":
        assert tree.feature[node] < 0, "we split where XGBoost stopped"
        assert math.isclose(tree.value[node], row.Gain, rel_tol=1e-4, abs_tol=1e-5)
        return True
    assert tree.feature[node] >= 0, "XGBoost split where we stopped"
    # The same gain, even when the split is another one. A better split on either side fails here.
    assert math.isclose(tree.gain[node], row.Gain, rel_tol=1e-4, abs_tol=1e-4)
    ours = goes_left(x[rows, tree.feature[node]], tree.threshold[node], tree.missing_left[node])
    theirs = goes_left(
        np.float32(x[rows, int(row.Feature[1:])]), np.float32(row.Split), row.Missing == row.Yes
    )
    yes, no = row.Yes, row.No
    if np.array_equal(ours, ~theirs):  # the same two groups, left and right swapped
        yes, no = no, yes
    elif not np.array_equal(ours, theirs):
        return False
    left = compare(tree, frame, tree.left[node], yes, x, rows[ours])
    return compare(tree, frame, tree.right[node], no, x, rows[~ours]) and left


SETTINGS = [{}, {"lam": 3.0}, {"least": 4.0}, {"gamma": 0.8}, {"gamma": 0.8, "lam": 3.0, "least": 4.0}]


@pytest.mark.parametrize("objective", ["squared_error", "logistic"])
@pytest.mark.parametrize("missing", [0.0, 0.2])
@pytest.mark.parametrize("method", ["exact", "hist"])
@pytest.mark.parametrize("extra", SETTINGS, ids=str)
def test_same_trees_as_xgboost(objective, missing, method, extra):
    if method == "exact" and "gamma" in extra:
        pytest.skip("its exact method applies gamma after growing the tree; see the test below")
    ties = 0
    for seed in range(5):
        x, y = made_up(objective, missing, seed)
        ours, theirs = both(x, y, objective, method, **extra)
        frame = theirs.trees_to_dataframe().set_index("ID")
        for k, tree in enumerate(ours.trees):
            if not compare(tree, frame, 0, f"{k}-0", x, np.arange(len(y))):
                ties += 1  # from here on the two models are different, and equally good so far
                break
        else:
            assert np.allclose(ours.predict(x), theirs.predict(xgb.DMatrix(x)), atol=2e-5, rtol=2e-5)
    # Rows with the same target and the same past have the same g and h, so yes/no targets can tie exactly.
    assert ties <= (1 if objective == "logistic" else 0)


def test_the_exact_method_of_xgboost_prunes_afterwards():
    """Why gamma is compared with its hist method only: exact keeps weak splits that lead to good ones."""
    x, y = made_up("logistic", 0.0, 4)
    kept = {}
    for method in ("exact", "hist"):
        frame = both(x, y, "logistic", method, gamma=0.8)[1].trees_to_dataframe()
        kept[method] = int(np.sum((frame.Feature != "Leaf") & (frame.Gain < 0.8)))
    assert kept["exact"] > 0 and kept["hist"] == 0


# ---- promises that hold for any table ----

wild = st.integers(1, 40).flatmap(
    lambda n: st.tuples(
        arrays(
            np.float64, (n, 3), elements=st.one_of(st.floats(-1e9, 1e9), st.just(math.nan), small.map(float))
        ),
        arrays(np.float64, n, elements=st.floats(-1e3, 1e3)),
    )
)


@settings(max_examples=150, deadline=None)
@given(wild, st.randoms())
def test_the_order_of_the_rows_changes_nothing(table, random):
    x, y = table
    order = list(range(len(y)))
    random.shuffle(order)
    p = Params(n_trees=1, max_depth=4)
    a, b = ReferenceBooster(p).fit(x, y), ReferenceBooster(p).fit(x[order], y[order])
    if a.start == b.start:  # the mean of floats may itself depend on the order
        assert a.trees == b.trees


@settings(max_examples=150, deadline=None)
@given(wild)
def test_every_tree_helps_on_the_training_rows(table):
    x, y = table
    model = ReferenceBooster(Params(n_trees=5, max_depth=3)).fit(x, y)
    errors, current = [], np.full(len(y), model.start)
    for tree in model.trees:
        errors.append(np.sum((y - current) ** 2))
        current = current + [tree.predict_row(row) for row in x]
    errors.append(np.sum((y - current) ** 2))
    assert all(b <= a * (1 + 1e-9) + 1e-9 for a, b in zip(errors, errors[1:]))
    assert np.array_equal(current, model.predict(x))


@settings(max_examples=150, deadline=None)
@given(wild)
def test_new_rows_go_where_their_bins_say(table):
    """Also for values exactly on a cut, and just beside one."""
    x, y = table
    model = ReferenceBooster(Params(n_trees=2, max_depth=4)).fit(x, y)
    binner = Binner(x, 255)
    cuts = np.array([c for cuts in binner.cuts for c in cuts[:-1]] + [math.nan])
    for v in np.concatenate([cuts, np.nextafter(cuts, -math.inf), np.nextafter(cuts, math.inf)]):
        row = np.array([v, v, v])
        bins = binner.transform(row[None])[0]
        for tree in model.trees:
            node = 0
            while (j := tree.feature[node]) >= 0:
                missing = bins[j] == binner.missing_bin(j)
                go_left = tree.missing_left[node] if missing else bins[j] <= tree.bin[node]
                node = tree.left[node] if go_left else tree.right[node]
            assert tree.predict_row(row) == tree.value[node]


def test_strange_but_fair_tables():
    y = [1.0, 2, 3]
    for x in ([[5], [5], [5]], [[math.nan]] * 3):  # nothing to split on
        assert np.allclose(ReferenceBooster(Params(n_trees=3)).fit(x, y).predict(x), 2)
    assert ReferenceBooster(Params(n_trees=0)).fit([[1], [2], [3]], y).predict([[1]]) == 2
    model = ReferenceBooster(Params(n_trees=20, reg_lambda=0)).fit([[math.nan], [1], [2]], y)
    assert np.allclose(model.predict([[math.nan], [1], [2]]), y, atol=0.01)


def test_wrong_tables_are_refused():
    for x, y in (
        ([1, 2], [1, 2]),
        ([[1], [2]], [1]),
        ([[math.inf], [1]], [1, 2]),
        ([[1], [2]], [1, math.nan]),
        (np.empty((0, 2)), []),
    ):
        with pytest.raises(ValueError):
            ReferenceBooster().fit(x, y)
    with pytest.raises(ValueError):
        ReferenceBooster(Params(n_trees=1)).fit([[1, 2], [3, 4]], [1, 2]).predict([[1]])
