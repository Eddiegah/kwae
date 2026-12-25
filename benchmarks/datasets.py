"""The tables of the race. `datasets.py NAME ...` prepares them; the race does not start without.

Every table becomes four files in data/NAME: training and test rows (float32) and their targets. Nothing is tuned on
the test rows.
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).parent.parent / "data"
OPENML = "https://data.openml.org/datasets"


@dataclass(frozen=True)
class Source:
    objective: str
    about: str
    url: str = ""  # empty: the file is made by another project, see `about`
    sha256: str = ""


SOURCES = {
    "brfss": Source(
        "logistic",
        "Who has diabetes? CDC health survey, trained on 2017, 2019 and 2021, tested on 2023. data/brfss.parquet is "
        "data/processed/brfss_clean.parquet of github.com/Eddiegah/reliable-ml-distribution-shift",
    ),
    "covertype": Source(
        "logistic",
        "Which tree grows here? The most common kind or another",
        f"{OPENML}/0000/1596/dataset_1596.pq",
        "93f923a6c2d649e22c6a8cb94ca9590ecfe47b30435527c3a1195079dd55790b",
    ),
    "higgs": Source(
        "logistic",
        "A Higgs boson or not? Simulated collisions",
        f"{OPENML}/0004/42769/dataset_42769.pq",
        "3b3dc3f6e17182eb9e5cee9548375d69564696344f4da74e24ac1cc18585bba9",
    ),
    "airlines": Source(
        "squared_error",
        "How many minutes late will a flight leave?",
        f"{OPENML}/0004/42728/dataset_42728.pq",
        "cecbd882816be5936646a75b59416b57240e3be0addc3cc8255449632390d6d2",
    ),
}


def read(name: str) -> pd.DataFrame:
    file, source = DATA / f"{name}.parquet", SOURCES[name]
    if not file.exists():
        if not source.url:
            sys.exit(f"{file} is missing. {source.about}")
        part = file.with_suffix(".part")
        urllib.request.urlretrieve(source.url, part)
        part.rename(file)
    if source.sha256 and hashlib.sha256(file.read_bytes()).hexdigest() != source.sha256:
        sys.exit(f"{file} is not the file these results were made with")
    return pd.read_parquet(file)


def numbers(frame: pd.DataFrame) -> pd.DataFrame:
    """Names become numbers in alphabetical order, the same for every engine."""
    out = {}
    for column in frame:
        values = frame[column]
        if not pd.api.types.is_numeric_dtype(values):
            values = values.astype("category")
            values = values.cat.reorder_categories(sorted(values.cat.categories)).cat.codes.where(values.notna())
        out[column] = values.astype("float32")
    return pd.DataFrame(out)


def split(name: str) -> tuple[pd.DataFrame, pd.Series, np.ndarray]:
    """Features, target, and which rows are for testing."""
    frame = read(name)
    if name == "brfss":
        x, y = frame.drop(columns=["diabetes", "survey_year", "state_fips"]), frame["diabetes"]
        return x, y, (frame["survey_year"] == 2023).to_numpy()
    target = {"covertype": "class", "higgs": "target", "airlines": "DepDelay"}[name]
    x, y = frame.drop(columns=target), frame[target]
    if name == "covertype":
        y = (y.astype(str) == y.astype(str).mode()[0]).astype(float)
    return x, y.astype(float), np.random.default_rng(42).random(len(frame)) < 0.2


def prepare(name: str) -> None:
    x, y, test = split(name)
    table, target = numbers(x).to_numpy(np.float32, copy=False), y.to_numpy(np.float64)
    folder = DATA / name
    folder.mkdir(exist_ok=True)
    for part, rows in (("train", ~test), ("test", test)):
        np.save(folder / f"x_{part}.npy", np.ascontiguousarray(table[rows]))
        np.save(folder / f"y_{part}.npy", target[rows])
    print(f"{name}: {(~test).sum():,} rows to train on, {test.sum():,} to test on, {table.shape[1]} features, "
          f"{np.isnan(table).mean():.1%} missing")  # fmt: skip


def load(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    folder = DATA / name
    return tuple(np.load(folder / f"{part}.npy") for part in ("x_train", "y_train", "x_test", "y_test"))


if __name__ == "__main__":
    for wanted in sys.argv[1:] or SOURCES:
        prepare(wanted)
