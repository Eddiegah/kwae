# kwae

A gradient boosting engine built from the original paper. *Kwae* is Twi for forest.

Work in progress. Finished so far: the readable reference version in [`src/kwae/reference.py`](src/kwae/reference.py),
which grows the same trees as XGBoost. Why it is the way it is: [`docs/DECISIONS.md`](docs/DECISIONS.md).

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"     # on Linux and Mac: .venv/bin/python
.venv/Scripts/python -m pytest -n 4                 # the tests
.venv/Scripts/python scripts/break_it.py            # plants 16 bugs; the tests must catch them all
```
