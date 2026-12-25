"""What "wrong" means. For every row: g, the slope of the loss, and h, how fast that slope changes.

The logistic function is written out with + - * / and rounding only. Every library has its own exp, and they
differ in the last digit. These steps give the same bits in Python and in C++.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

Floats = NDArray[np.float64]

_LN2_HIGH = 6.93147180369123816490e-01  # ln 2 in two parts, so that k * ln 2 can be taken off without loss
_LN2_LOW = 1.90821492927058770002e-10
_INV_LN2 = 1.44269504088896338700e00
_TERMS = [1.0]
for _k in range(1, 14):
    _TERMS.append(_TERMS[-1] / _k)  # 1 / k!


def exp(x: Floats) -> Floats:
    """e to the x, for x in [-700, 700]: x = k ln 2 + r with r small, a short series for e^r, times 2^k."""
    k = np.rint(x * _INV_LN2)
    r = (x - k * _LN2_HIGH) - k * _LN2_LOW
    total = np.full_like(r, _TERMS[-1])
    for term in reversed(_TERMS[:-1]):
        total = total * r + term
    return np.ldexp(total, k.astype(np.int32))


def sigmoid(x: Floats) -> Floats:
    return 1.0 / (1.0 + exp(-np.clip(x, -700.0, 700.0)))


def starting_score(objective: str, y: Floats) -> float:
    """The best single answer for everybody: the mean, or the log-odds of the mean."""
    mean = float(np.mean(y))
    if objective == "squared_error":
        return mean
    if not np.all((y == 0) | (y == 1)):
        raise ValueError("logistic needs targets that are 0 or 1")
    if mean in (0.0, 1.0):
        raise ValueError("logistic needs both classes in the training rows")
    return float(np.log(mean / (1 - mean)))


def gradients(objective: str, y: Floats, score: Floats) -> tuple[Floats, Floats]:
    if objective == "squared_error":  # loss (score - y)^2 / 2
        return score - y, np.ones_like(y)
    p = sigmoid(score)  # loss -y log p - (1 - y) log(1 - p)
    return p - y, np.maximum(p * (1.0 - p), 1e-16)


def answer(objective: str, score: Floats) -> Floats:
    return score if objective == "squared_error" else sigmoid(score)
