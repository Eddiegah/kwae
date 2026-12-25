"""The small parts, each checked on its own."""

import math
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from kwae.binning import Binner, find_cuts
from kwae.objectives import exp, gradients, sigmoid, starting_score
from kwae.params import Params
from kwae.reference import to_whole

numbers = st.floats(allow_nan=False, allow_infinity=False, width=64)
columns = arrays(
    np.float64,
    st.integers(1, 80),
    elements=st.one_of(numbers, st.just(math.nan), st.integers(-3, 3).map(float)),
)


def test_exp_is_right_to_the_last_digits():
    x = np.concatenate(
        [np.linspace(-700, 700, 20001), np.random.default_rng(0).normal(size=20000), [0.0, 1e-300]]
    )
    truth = np.array([math.exp(v) for v in x])
    assert np.max(np.abs(exp(x) - truth) / np.spacing(truth)) <= 2


def test_sigmoid_stays_between_0_and_1():
    x = np.array([-1e300, -800.0, -5.0, 0.0, 5.0, 800.0, 1e300])
    p = sigmoid(x)
    assert p[3] == 0.5 and np.all((p >= 0) & (p <= 1)) and np.all(np.diff(p) >= 0)


@pytest.mark.parametrize("objective", ["squared_error", "logistic"])
def test_g_and_h_are_the_slopes_of_the_loss(objective):
    rng = np.random.default_rng(1)
    s, y, e = rng.normal(size=200) * 2, rng.integers(0, 2, 200).astype(float), 1e-4

    def loss(s):
        return (s - y) ** 2 / 2 if objective == "squared_error" else np.logaddexp(0, s) - y * s

    g, h = gradients(objective, y, s)
    assert np.allclose(g, (loss(s + e) - loss(s - e)) / (2 * e), atol=1e-6)
    assert np.allclose(h, (loss(s + e) - 2 * loss(s) + loss(s - e)) / e**2, atol=1e-5)


def test_starting_score_is_the_best_single_answer():
    y = np.array([0.0, 0, 0, 1])
    assert starting_score("squared_error", y) == 0.25
    assert math.isclose(1 / (1 + math.exp(-starting_score("logistic", y))), 0.25)
    for bad in ([0.0, 2.0], [1.0, 1.0]):
        with pytest.raises(ValueError):
            starting_score("logistic", np.array(bad))


@given(arrays(np.float64, st.integers(1, 60), elements=st.floats(-1e6, 1e6)), st.randoms())
def test_whole_numbers_add_up_the_same_in_any_order(values, random):
    whole, unit = to_whole(values)
    shuffled = list(range(len(values)))
    random.shuffle(shuffled)
    assert whole.sum() == whole[shuffled].sum()
    # Each number moved by at most half a unit, and a unit is at most 2^-29 of the largest.
    assert all(
        abs(Fraction(float(v)) - int(w) * Fraction(unit)) <= Fraction(unit) / 2 for v, w in zip(values, whole)
    )
    assert not np.any(values) or unit <= np.max(np.abs(values)) * 2.0**-29


@given(columns, st.integers(2, 255))
def test_bins_keep_the_order_and_agree_with_the_cuts(column, max_bins):
    binner = Binner(column[:, None], max_bins)
    cuts, bins = binner.cuts[0], binner.transform(column[:, None])[:, 0]
    assert len(cuts) <= max_bins and cuts[-1] == math.inf and np.all(np.diff(cuts) > 0)
    for x, b in zip(column, bins):
        if math.isnan(x):
            assert b == len(cuts)
        else:
            assert all((x < c) == (b <= k) for k, c in enumerate(cuts))
    present = set(bins[~np.isnan(column)].tolist())
    assert not present or present == set(range(len(cuts)))  # no bin is ever empty


@given(columns)
def test_few_values_get_a_bin_each(column):
    different = len(np.unique(column[~np.isnan(column)]))
    assert len(find_cuts(column, 255)) == max(1, different)


def test_many_values_are_shared_out_evenly():
    column = np.random.default_rng(2).lognormal(sigma=3, size=50_000)
    counts = np.bincount(Binner(column[:, None], 255).transform(column[:, None])[:, 0])
    assert len(counts) == 255 and counts.min() >= 195 and counts.max() <= 198


@pytest.mark.parametrize(
    "bad",
    [{"objective": "x"}, {"learning_rate": 0}, {"max_bins": 256}, {"reg_lambda": -1}, {"max_depth": -1}],
)
def test_wrong_settings_are_refused(bad):
    with pytest.raises(ValueError):
        Params(**bad)


def test_bins_divide_exactly_when_they_can():
    column = np.random.default_rng(3).permutation(510).astype(float)
    assert set(np.bincount(Binner(column[:, None], 255).transform(column[:, None])[:, 0])) == {2}
