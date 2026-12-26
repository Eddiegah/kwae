from typing import Any

import numpy as np
from numpy.typing import NDArray

def train(
    x: NDArray[Any],
    y: NDArray[np.float64],
    start: float,
    logistic: bool,
    trees: int,
    learning_rate: float,
    max_depth: int,
    reg_lambda: float,
    gamma: float,
    min_child_weight: float,
    max_bins: int,
    threads: int,
) -> tuple[dict[str, NDArray[Any]], dict[str, float]]: ...
def predict(x: NDArray[Any], forest: dict[str, NDArray[Any]], start: float, threads: int) -> NDArray[np.float64]: ...
def explain(x: NDArray[Any], forest: dict[str, NDArray[Any]], threads: int) -> NDArray[np.float64]: ...
def sigmoid(x: NDArray[np.float64]) -> NDArray[np.float64]: ...
