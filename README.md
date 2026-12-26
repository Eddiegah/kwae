# kwae

**The machine learning method behind XGBoost, written from the original paper.** It gives the same accuracy as XGBoost
and LightGBM, and on the laptop it was built on it trains faster than both in seven of eight races. *Kwae* is Twi for
forest.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/race_dark.svg">
  <img alt="Training time of kwae, LightGBM and XGBoost on four tables. The numbers are in docs/BENCHMARKS.md" src="docs/figures/race_light.svg">
</picture>

This is one laptop with four cores, and LightGBM wins one of the races on a single thread.
[`BENCHMARKS.md`](docs/BENCHMARKS.md) has every result and what they do not say.

## Use it

```bash
git clone https://github.com/Eddiegah/kwae.git
pip install ./kwae        # needs Python 3.11 or newer and a C++20 compiler
```

```python
import numpy as np
from kwae import Booster, Params

rng = np.random.default_rng(0)
x = rng.normal(size=(100_000, 5))
x[rng.random(x.shape) < 0.1] = np.nan  # NaN means missing: no need to fill anything in
y = np.nan_to_num(x[:, 0]) > np.nan_to_num(x[:, 1])

model = Booster(Params(objective="logistic", n_trees=100, learning_rate=0.1)).fit(x, y)
model.predict(x[:3])  # probabilities
average, values = model.explain(x[:3])  # how far each feature moved each prediction
model.save("model.kwae")
Booster.load("model.kwae")  # numbers only, no code: safe to open
```

## How it works

1. Start with one guess for everybody.
2. For every row, ask how wrong the guess is and in which direction.
3. Grow a small tree that puts rows that are wrong in the same direction together.
4. Move every row a little by the value of its leaf. Go back to 2.

There are two engines. [`reference.py`](src/kwae/reference.py) is plain Python that follows the paper, with the numbers
of its equations. [`engine.cpp`](src/cpp/engine.cpp) is the fast one, in C++20.

**The idea that everything rests on: whole numbers.** Other engines add up floats, and a sum of floats depends on the
order of adding. This one first rounds to whole multiples of a tiny unit, about 30 bits. That has three consequences:

* Any number of threads gives exactly the same trees.
* Only the smaller half of a split has to be counted. The other half is the parent minus that one, without any error.
* The fast engine can be tested against the readable one for *equality*, not for "close enough".

## Why you can trust it

* **The two engines agree to the last bit**, on 500 random tables full of missing, repeated and extreme values, and with
  1, 2, 3, 8 and 13 threads. The C++ code gives the same bits when compiled with MSVC and with GCC.
* **It grows the same trees as XGBoost.** The only differences allowed are proven ties, where two splits are equally good.
* **No better split exists.** On 400 small tables every possible split is tried, with exact fractions.
* **Explanations** equal the textbook definition of a Shapley value, and XGBoost's own explanations of the same trees.
* **Damaged files are refused.** The C++ code follows links without looking back, so every link is checked first.
* **The tests are tested.** `scripts/break_it.py` plants 36 bugs, one at a time. The tests catch every one.

## What if people skip questions?

A study on a real health survey, 1.7 million people, in [`STUDY.md`](docs/STUDY.md). Filling gaps with a typical value
looks harmless: the usual score hardly changes. But the model then **quietly underestimates the risk**.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/skipped_dark.svg">
  <img alt="With 80% of answers skipped, a model with filled gaps predicts an average risk of 5% where the truth is 14.3%. The numbers are in docs/STUDY.md" src="docs/figures/skipped_light.svg">
</picture>

## What it cannot do

Only yes/no answers and numbers can be predicted, not one of many classes. The table must fit in memory. There is no
early stopping, no weights for rows, no random sampling, no graphics card and no cluster. XGBoost and LightGBM have all
of that, and years of use by many people. Use them for real work, and this to see how they do it.

## Work on it

```bash
python -m venv .venv && . .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install ".[dev,bench]"
python scripts/build.py                          # compiles the engine next to the Python files
python -m pytest -n 4                            # the tests, about a minute
python scripts/break_it.py                       # plants the bugs, several minutes
python benchmarks/datasets.py && python benchmarks/race.py    # the race, about half an hour
```

The first of the four tables, `brfss`, has to be made with
[another project of mine](https://github.com/Eddiegah/reliable-ml-distribution-shift). The rest is downloaded.

## Read more

[`REPORT.md`](docs/REPORT.md) the whole story in a few minutes ·
[`DECISIONS.md`](docs/DECISIONS.md) why everything is the way it is ·
[`BENCHMARKS.md`](docs/BENCHMARKS.md) · [`STUDY.md`](docs/STUDY.md)

The papers: [XGBoost](https://arxiv.org/abs/1603.02754) (Chen and Guestrin, 2016),
[LightGBM](https://papers.nips.cc/paper/6907-lightgbm-a-highly-efficient-gradient-boosting-decision-tree) (Ke and
others, 2017), [TreeSHAP](https://arxiv.org/abs/1802.03888) (Lundberg, Erion and Lee, 2018).

MIT License. Made by Edmund Eric Gah.
