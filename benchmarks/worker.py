"""One engine, one table, one process. Prints what happened as one line of JSON.

All engines get the same table in memory and the same settings, and the clock covers everything from that table to a
finished model: also sorting values into bins.
"""

from __future__ import annotations

import json
import sys
import time

import datasets
import numpy as np
import psutil

ENGINES = ("kwae", "xgboost", "lightgbm")


def train_kwae(x, y, objective, trees, depth, bins, threads):
    from kwae import Booster, Params

    p = Params(objective, trees, learning_rate=0.1, max_depth=depth, max_bins=bins)
    model = Booster(p, threads).fit(x, y)
    return model.predict, model.seconds


def train_xgboost(x, y, objective, trees, depth, bins, threads):
    import xgboost as xgb

    settings = {
        "objective": {"logistic": "binary:logistic", "squared_error": "reg:squarederror"}[objective],
        "eta": 0.1, "max_depth": depth, "lambda": 1, "min_child_weight": 1, "base_score": float(y.mean()),
        "tree_method": "hist", "max_bin": bins + 1, "nthread": threads,
    }  # fmt: skip
    model = xgb.train(settings, xgb.QuantileDMatrix(x, y, max_bin=bins + 1, nthread=threads), trees)
    return model.inplace_predict, {}


def train_lightgbm(x, y, objective, trees, depth, bins, threads):
    import lightgbm as lgb

    # LightGBM grows leaf by leaf. With 2^depth leaves allowed and the depth limited, it ends at the same trees.
    settings = {
        "objective": {"logistic": "binary", "squared_error": "regression"}[objective],
        "learning_rate": 0.1, "max_depth": depth, "num_leaves": 2**depth, "lambda_l2": 1,
        "min_sum_hessian_in_leaf": 1, "min_data_in_leaf": 1, "min_data_in_bin": 1, "max_bin": bins,
        "num_threads": threads, "verbose": -1,
    }  # fmt: skip
    model = lgb.train(settings, lgb.Dataset(x, y), trees)
    return lambda rows: model.predict(rows, num_threads=threads), {}


def scores(objective, y, p):
    if objective == "squared_error":
        return {"rmse": float(np.sqrt(np.mean((p - y) ** 2)))}
    from sklearn.metrics import log_loss, roc_auc_score

    return {"auc": float(roc_auc_score(y, p)), "log_loss": float(log_loss(y, np.asarray(p, np.float64)))}


def peak() -> int:
    memory = psutil.Process().memory_info()
    if sys.platform == "win32":
        return memory.peak_wset
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


def main() -> None:
    engine, name = sys.argv[1:3]
    trees, depth, bins, threads = map(int, sys.argv[3:7])
    train = globals()[f"train_{engine}"]
    objective = datasets.SOURCES[name].objective
    x, y, x_test, y_test = datasets.load(name)
    some = slice(None, None, len(y) // 2000)
    train(x[some].copy(), y[some].copy(), objective, 2, 2, bins, threads)[0](
        x[:10]
    )  # loads the library, starts its threads
    before = psutil.Process().memory_info().rss
    begin = time.perf_counter()
    predict, parts = train(x, y, objective, trees, depth, bins, threads)
    trained = time.perf_counter()
    memory = peak() - before
    begin_predict = time.perf_counter()
    p = predict(x_test)
    end = time.perf_counter()
    result = {"train": trained - begin, "predict": end - begin_predict, "memory": memory, "parts": parts}
    print(json.dumps(result | scores(objective, y_test, p)))


if __name__ == "__main__":
    main()
