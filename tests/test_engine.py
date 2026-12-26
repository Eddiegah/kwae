"""The fast engine must equal the readable one: not nearly, but to the last bit."""

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from kwae import Booster, Params, ReferenceBooster, _engine
from kwae.objectives import sigmoid

values = st.one_of(st.floats(-1e9, 1e9), st.just(math.nan), st.integers(-3, 3).map(float), st.floats(-1e-300, 1e-300))
tables = st.tuples(st.integers(1, 60), st.integers(1, 9)).flatmap(
    lambda shape: st.tuples(
        arrays(np.float64, shape, elements=values),
        arrays(
            np.float64,
            shape[0],
            elements=st.one_of(st.floats(-1e3, 1e3), st.integers(0, 2).map(float), st.floats(0, 1e-310)),
        ),
    )
)
params = st.builds(
    Params,
    objective=st.sampled_from(["squared_error", "logistic"]),
    n_trees=st.integers(0, 4),
    learning_rate=st.sampled_from([0.1, 0.3, 1.0]),
    max_depth=st.integers(0, 6),
    reg_lambda=st.sampled_from([0.0, 1.0, 3.7]),
    gamma=st.sampled_from([0.0, 0.5]),
    min_child_weight=st.sampled_from([0.0, 1.0, 2.5]),
    max_bins=st.sampled_from([2, 3, 16, 255]),
)


def assert_equal(slow, fast, *queries):
    assert fast.start == slow.start
    assert fast.trees == slow.trees
    for x in queries:
        assert np.array_equal(fast.predict(x), slow.predict(x))


@settings(max_examples=500, deadline=None)
@given(tables, params, st.integers(1, 4))
def test_any_table_any_settings(table, p, threads):
    x, y = table
    if p.objective == "logistic":
        y = (y > np.median(y)).astype(float)
        if y.min() == y.max():
            y[0] = 1 - y[0]
        if len(y) == 1:
            return
    slow = ReferenceBooster(p).fit(x, y)
    cuts = [t for tree in slow.trees for t, f in zip(tree.threshold, tree.feature) if f >= 0 and t < math.inf]
    on_the_cuts = np.tile(np.array([*cuts, math.nan])[:, None], x.shape[1])
    assert_equal(slow, Booster(p, threads).fit(x, y), x, on_the_cuts)


def big(objective, rows=40_000, cols=7):
    """Enough rows for the engine to share out every part of the work: it handles 16,384 at a time."""
    rng = np.random.default_rng(5)
    x = rng.normal(size=(rows, cols))
    x[:, 1] = rng.integers(0, 6, rows)  # few values
    x[:, 2] = np.round(np.exp(2 * x[:, 2]))  # one very common value and a long tail
    x[:, 3] = np.nan  # nothing at all
    x[rng.random(rows) < 0.3, 4] = np.nan
    signal = np.sin(2 * x[:, 0]) + 0.3 * x[:, 1] + np.isnan(x[:, 4]) + rng.normal(size=rows)
    return x, signal if objective == "squared_error" else (signal > 1).astype(float)


@pytest.mark.parametrize("objective", ["squared_error", "logistic"])
def test_big_table_and_any_number_of_threads(objective):
    x, y = big(objective)
    p = Params(objective, n_trees=3, max_depth=7)
    slow = ReferenceBooster(p).fit(x, y)
    for threads in (1, 2, 3, 8, 13):
        assert fast_trees(p, threads, x, y) == slow.trees
    fast = Booster(p, 3).fit(x, y)
    assert np.array_equal(fast.predict(x[:3000]), slow.predict(x[:3000]))
    small = x.astype(np.float32)
    assert fast_trees(p, 4, small, y) == ReferenceBooster(p).fit(small, y).trees


def fast_trees(p, threads, x, y):
    return Booster(p, threads).fit(x, y).trees


def test_flags_that_share_a_column():
    """One flag per row at most, as in "soil type 1", "soil type 2", and rare features with more to say."""
    rng = np.random.default_rng(7)
    rows = 30_000
    kind, x = rng.integers(0, 40, rows), np.zeros((rows, 48))
    x[np.arange(rows), kind] = 1
    x[:, 40] = rng.normal(size=rows)
    x[:, 41] = np.where(kind == 3, np.nan, 5)  # missing exactly when flag 3 is set
    x[:, 42] = np.where(kind == 4, rng.integers(-9, 9, rows), 0)
    x[:, 43] = np.where(kind < 30, 7, rng.normal(size=rows))
    x[:, 44:] = np.where(rng.random((rows, 4)) < 0.01, rng.normal(size=(rows, 4)), 0)  # these overlap now and then
    y = np.sin(kind) + x[:, 40] + x[:, 42] / 5 + np.nan_to_num(x[:, 41]) + rng.normal(size=rows)
    p = Params(n_trees=3, max_depth=7)
    slow = ReferenceBooster(p).fit(x, y)
    assert len({f for tree in slow.trees for f in tree.feature if 0 <= f < 40}) > 10
    for threads in (1, 5):
        assert fast_trees(p, threads, x, y) == slow.trees


@pytest.mark.parametrize("threads", [1, 4])
def test_trees_that_end_in_single_rows(threads):
    """Most nodes are too small to split here. Histograms of such nodes are given back early, but only once."""
    rng = np.random.default_rng(10)
    x, y = rng.normal(size=(600, 5)), rng.normal(size=600)
    p = Params(n_trees=4, max_depth=14, min_child_weight=0)
    assert fast_trees(p, threads, x, y) == ReferenceBooster(p).fit(x, y).trees


def test_the_way_the_table_lies_in_memory_changes_nothing():
    x, y = big("squared_error", rows=5000)
    x = x.astype(np.float32)
    wide = np.zeros((10_000, 14), np.float32)
    wide[::2, ::2] = x
    p = Params(n_trees=3)
    slow = ReferenceBooster(p).fit(x, y)
    for same in (
        x,
        x.astype(float),
        np.asfortranarray(x),
        wide[::2, ::2],
        x[::-1][::-1],
        x[:, ::-1][:, ::-1],
    ):
        assert_equal(slow, Booster(p).fit(same, y), same[:500])
    whole = np.arange(12).reshape(6, 2)
    assert_equal(ReferenceBooster(p).fit(whole, range(6)), Booster(p).fit(whole, range(6)), whole)


def test_wrong_tables_are_refused():
    fine = [[1.0], [2.0]]
    for x, y in (
        ([1, 2], [1, 2]),
        (fine, [1]),
        ([[math.inf], [1]], [1, 2]),
        (fine, [1, math.nan]),
        (fine, [1, 1e200]),
    ):
        with pytest.raises(ValueError):
            Booster().fit(x, y)
    with pytest.raises(ValueError):
        Booster().fit(np.empty((0, 2)), [])
    with pytest.raises(ValueError):
        Booster().predict(fine)
    with pytest.raises(ValueError):
        Booster(Params(n_trees=1)).fit(fine, [1, 2]).predict([[1, 2]])
    with pytest.raises(ValueError):
        Booster(n_threads=-1)


def test_sigmoid_has_the_same_bits():
    """Rounding g and h hides nearly every wrong last digit from the trees, so this is tested directly."""
    rng = np.random.default_rng(6)
    x = np.concatenate(
        [rng.normal(size=300_000) * 3, rng.uniform(-750, 750, 300_000), [0.0, -0.0, 1e300, -1e300, 5e-324]]
    )
    assert np.array_equal(_engine.sigmoid(x), sigmoid(x))


@pytest.mark.parametrize("size", [5e-324, 1e-315, 1e-200, 1e99])
def test_very_small_and_very_large_targets(size):
    x, y = np.arange(6.0)[:, None], np.array([0, 1, 1, 0, 1, 1]) * size
    p = Params(n_trees=3, learning_rate=1, reg_lambda=0)
    slow = ReferenceBooster(p).fit(x, y)
    assert_equal(slow, Booster(p).fit(x, y), x)
    assert np.all(np.abs(slow.predict(x)) <= size)
