# kwae

A gradient boosting engine built from the original paper. *Kwae* is Twi for forest.

There are two engines. [`src/kwae/reference.py`](src/kwae/reference.py) is plain Python that follows the paper and
grows the same trees as XGBoost. [`src/cpp/engine.cpp`](src/cpp/engine.cpp) is the fast one, in C++20, and must grow
the same trees as the first one to the last bit, with any number of threads.

Work in progress: the benchmarks on real data are still to come. Why everything is the way it is:
[`docs/DECISIONS.md`](docs/DECISIONS.md).

```python
from kwae import Booster, Params

model = Booster(Params(objective="logistic", n_trees=100, learning_rate=0.1)).fit(x, y)  # NaN means missing
model.predict(new_x)  # probabilities
```

```bash
python -m venv .venv
.venv/Scripts/python -m pip install ".[dev]"        # on Linux and Mac: .venv/bin/python
.venv/Scripts/python scripts/build.py               # compiles the C++ engine
.venv/Scripts/python -m pytest -n 4                 # the tests
.venv/Scripts/python scripts/break_it.py            # plants 26 bugs; the tests must catch them all
```
