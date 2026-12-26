import json
import math

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from kwae import Booster, Params
from kwae.storage import TYPES, Model, what_is_wrong


@pytest.fixture(scope="module")
def model():
    rng = np.random.default_rng(8)
    x = rng.normal(size=(3000, 4))
    x[rng.random(x.shape) < 0.1] = np.nan
    y = (np.nan_to_num(x[:, 0] * x[:, 1]) + rng.normal(size=3000) > 0).astype(float)
    return Booster(Params("logistic", n_trees=6, max_depth=5, gamma=0.1)).fit(x, y), x


def test_a_saved_model_is_the_same_model(model, tmp_path):
    fast, x = model
    fast.save(tmp_path / "model.kwae")
    again = Booster.load(tmp_path / "model.kwae")
    assert again.params == fast.params and again.trees == fast.trees
    assert np.array_equal(again.predict(x), fast.predict(x))
    assert np.array_equal(again.explain(x[:50]).values, fast.explain(x[:50]).values)
    empty = Booster(Params(n_trees=0)).fit([[1.0], [2.0]], [3, 5])
    empty.save(tmp_path / "empty")
    assert Booster.load(tmp_path / "empty").predict([[9.0]]) == 4


def test_not_a_model(tmp_path):
    with pytest.raises(ValueError):
        Booster().save(tmp_path / "x")
    for content in (b"", b"hello", b"PK\x03\x04 not really a zip"):
        (tmp_path / "x").write_bytes(content)
        with pytest.raises(ValueError):
            Booster.load(tmp_path / "x")
    np.savez(tmp_path / "other.npz", a=np.arange(3))
    np.savez(tmp_path / "code.npz", about=np.array([{"a": 1}], dtype=object))  # needs pickle, which could run code
    for name in ("other.npz", "code.npz"):
        with pytest.raises(ValueError):
            Booster.load(tmp_path / name)


@settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(st.data())
def test_one_wrong_number_never_crashes(model, tmp_path, data):
    """Refused, or harmless: whatever is loaded must give an answer for every row."""
    fast, x = model
    fast.save(tmp_path / "good")
    with np.load(tmp_path / "good") as file:
        parts = {name: file[name].copy() for name in file.files}
    name = data.draw(st.sampled_from(list(TYPES)))
    whole = parts[name].dtype.kind in "iu"
    at = data.draw(st.integers(0, parts[name].size - 1))
    limits = np.iinfo(parts[name].dtype) if whole else None
    choices = [0.0, -1.0, math.nan, math.inf]
    if whole:
        now = int(parts[name][at])
        choices = [v for v in (limits.min, limits.max, 0, now - 1, now + 1) if limits.min <= v <= limits.max]
    parts[name][at] = data.draw(st.sampled_from(choices))
    with open(tmp_path / "bad", "wb") as file:
        np.savez(file, **parts)
    try:
        loaded = Booster.load(tmp_path / "bad")
    except ValueError:
        return
    assert np.all(np.isfinite(loaded.predict(x[:200]))) and np.all(np.isfinite(loaded.explain(x[:20]).values))


def test_links_that_are_wrong_by_one(model):
    """The smallest mistakes a check can overlook: a node that is its own child, and a child just outside the tree."""
    fast, _ = model
    forest, second = fast._forest, int(fast._forest["first"][1])
    good = Model(fast.params, fast.start, fast.n_features, forest)
    assert what_is_wrong(good) is None
    size = int(forest["first"][2]) - second
    for left in (0, size - 1):  # of the first node of the second tree
        links = {side: forest[side].copy() for side in ("left", "right")}
        links["left"][second], links["right"][second] = left, left + 1
        assert what_is_wrong(good._replace(forest=forest | links)) is not None


@pytest.mark.parametrize(
    "change", [{"kwae": 99}, {"n_features": 1}, {"start": math.nan}, {"params": {"n_trees": 5}}, {"params": 3}]
)
def test_a_wrong_description_is_refused(model, tmp_path, change):
    model[0].save(tmp_path / "good")
    with np.load(tmp_path / "good") as file:
        parts = {name: file[name] for name in file.files}
    parts["about"] = np.array(json.dumps(json.loads(str(parts["about"])) | change))
    np.savez(tmp_path / "bad.npz", **parts)
    with pytest.raises(ValueError):
        Booster.load(tmp_path / "bad.npz")
