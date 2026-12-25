# kwae

A gradient boosting engine built from the original paper. *Kwae* is Twi for forest.

There are two engines. [`src/kwae/reference.py`](src/kwae/reference.py) is plain Python that follows the paper and
grows the same trees as XGBoost. [`src/cpp/engine.cpp`](src/cpp/engine.cpp) is the fast one, in C++20, and must grow
the same trees as the first one to the last bit, with any number of threads.

| Training, 100 trees, 8 threads | Rows | kwae | LightGBM | XGBoost |
|---|---:|---:|---:|---:|
| Who has diabetes? (CDC survey) | 1.3 million | **6.7 s** | 8.7 s | 13.9 s |
| Which tree grows here? | 0.5 million | **2.1 s** | 2.3 s | 4.5 s |
| Higgs boson or not? | 0.8 million | **5.7 s** | 7.8 s | 8.9 s |
| How late will the flight leave? | 8 million | **24.4 s** | 29.8 s | 42.0 s |

The accuracy is a tie. This is one laptop with four cores, and LightGBM wins one of the races on a single thread:
[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) has all results and what they do not say. Why everything is the way it is:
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
.venv/Scripts/python scripts/break_it.py            # plants 29 bugs; the tests must catch them all
```
