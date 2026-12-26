"""One model in one file: a NumPy .npz without pickle.

The C++ engine follows the links between nodes without looking back, so a damaged file could send it anywhere. Every
link is therefore checked here first.
"""

from __future__ import annotations

import dataclasses
import json
import os
import zipfile
import zlib
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from kwae.params import Params

VERSION = 1
TYPES = {
    "first": np.int64,
    "feature": np.int32,
    "bin": np.int32,
    "threshold": np.float64,
    "missing_left": np.uint8,
    "left": np.int32,
    "right": np.int32,
    "value": np.float64,
    "gain": np.float64,
    "cover": np.float64,
}


class Model(NamedTuple):
    params: Params
    start: float
    n_features: int
    forest: dict[str, NDArray[Any]]


def save(path: str | os.PathLike[str], model: Model) -> None:
    about = {
        "kwae": VERSION,
        "params": dataclasses.asdict(model.params),
        "start": model.start,
        "n_features": model.n_features,
    }
    with open(path, "wb") as file:  # an open file, because np.savez adds .npz to a bare name
        np.savez_compressed(file, about=np.array(json.dumps(about)), **model.forest)  # type: ignore[arg-type]


def load(path: str | os.PathLike[str]) -> Model:
    try:
        with np.load(path, allow_pickle=False) as file:
            about = json.loads(str(file["about"]))
            if about["kwae"] != VERSION:
                raise ValueError(f"made by another version of kwae: {about['kwae']}")
            forest = {name: file[name] for name in TYPES}
        model = Model(Params(**about["params"]), float(about["start"]), int(about["n_features"]), forest)
    except (KeyError, TypeError, AttributeError, EOFError, NotImplementedError, zipfile.BadZipFile, zlib.error) as e:
        raise ValueError(f"{os.fspath(path)} is not a kwae model, or it is damaged") from e
    if problem := what_is_wrong(model):
        raise ValueError(f"{os.fspath(path)} is damaged: {problem}")
    return model


def what_is_wrong(model: Model) -> str | None:
    f, first = model.forest, model.forest["first"]
    nodes = f["feature"].size
    for name, kind in TYPES.items():
        if f[name].dtype != kind or f[name].ndim != 1:
            return f"{name} has the wrong type"
        if name != "first" and f[name].size != nodes:
            return f"{name} has the wrong length"
    if not first.size or first[0] != 0 or first[-1] != nodes or np.any(np.diff(first) < 1):
        return "the trees do not follow each other"
    if first.size - 1 != model.params.n_trees:
        return "the number of trees is wrong"
    if not np.isfinite(model.start) or model.n_features < 0:
        return "impossible numbers"
    if not all(np.all(np.isfinite(f[name])) for name in ("value", "gain", "cover")) or np.any(np.isnan(f["threshold"])):
        return "impossible numbers"
    if np.any(f["cover"] <= 0) or np.any(f["missing_left"] > 1):
        return "impossible numbers"
    sizes = np.diff(first)
    place = np.arange(nodes) - np.repeat(first[:-1], sizes)  # within its own tree
    split = f["feature"] >= 0
    if np.any(f["feature"] < -1) or np.any(f["feature"] >= model.n_features):
        return "a node asks for a feature that does not exist"
    # Children after their parent: a walk always moves forward, so it always ends.
    if np.any(f["left"][split] <= place[split]) or np.any(f["right"][split] != f["left"][split].astype(np.int64) + 1):
        return "a link points the wrong way"
    if np.any(f["right"][split] >= np.repeat(sizes, sizes)[split]):
        return "a link leaves its tree"
    return None
