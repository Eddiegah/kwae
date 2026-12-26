"""Two questions about the diabetes survey, for benchmarks/results/study.json (about two minutes).

1. What if people skip questions? Trained on 2017, 2019 and 2021, tested on 2023, with answers blanked at random.
2. What if the model gets old? Trained on 2017 only and used on later years, next to a model of the same year.
"""

from __future__ import annotations

import json

import datasets
import numpy as np
from sklearn.metrics import log_loss, roc_auc_score

from kwae import Booster, Params

SETTINGS = Params("logistic", n_trees=100, learning_rate=0.1)
SEEDS = 3


def score(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    return {
        "auc": float(roc_auc_score(y, p)),
        "log_loss": float(log_loss(y, p)),
        "predicted": float(p.mean()),
        "actual": float(y.mean()),
    }


def blank(x: np.ndarray, share: float | np.ndarray, seed: int) -> np.ndarray:
    out = x.copy()
    out[np.random.default_rng(seed).random(x.shape, np.float32) < share] = np.nan
    return out


def skipped_questions(names: list[str]) -> dict[str, object]:
    x, y, x_test, y_test = datasets.load("brfss")
    middle = np.nanmedian(x, axis=0)

    def fill(table: np.ndarray) -> np.ndarray:
        return np.where(np.isnan(table), middle, table)

    # Every training person skips another share of the questions, between none and 80%.
    shares = np.random.default_rng(1).uniform(0, 0.8, (len(x), 1)).astype(np.float32)
    models = {
        "as is": Booster(SETTINGS).fit(x, y),
        "filled": Booster(SETTINGS).fit(fill(x), y),
        "prepared": Booster(SETTINGS).fit(blank(x, shares, 2), y),
    }

    def ask(name: str, table: np.ndarray) -> np.ndarray:
        return models[name].predict(fill(table) if name == "filled" else table)

    by_share = []
    for share in (0.0, 0.1, 0.2, 0.4, 0.6, 0.8):
        for seed in range(SEEDS if share else 1):
            table = blank(x_test, share, 100 + seed)
            for name in models:
                by_share.append({"share": share, "seed": seed, "model": name, **score(y_test, ask(name, table))})
    some = np.random.default_rng(3).choice(len(x_test), 20_000, replace=False)
    weight = np.abs(models["as is"].explain(x_test[some]).values).mean(axis=0)
    by_question = []
    for j, question in enumerate(names):
        table = x_test.copy()
        table[:, j] = np.nan
        for name in models:
            found = score(y_test, ask(name, table))
            by_question.append({"question": question, "model": name, "weight": float(weight[j]), **found})
    # An invented person, so that nobody's real answers are printed.
    person = {
        "high_bp": 1, "high_chol": 1, "hvy_alcohol": 0, "smoker": 0, "stroke": 0, "diff_walking": 0, "heart_disease": 0,
        "phys_activity": 0, "bmi": 34, "gen_health": 4, "mental_health_days": 2, "physical_health_days": 5,
        "sex_female": 1, "age_group": 10, "education": 5,
    }  # fmt: skip
    row = np.array([[person[name] for name in names]], np.float32)
    why = models["as is"].explain(row)
    example = {
        "person": person,
        "probability": float(models["as is"].predict(row)[0]),
        "average": why.average,
        "values": dict(zip(names, why.values[0].tolist())),
    }
    return {"by_share": by_share, "by_question": by_question, "example": example}


def old_model() -> list[dict[str, object]]:
    frame = datasets.read("brfss")
    year = frame["survey_year"].to_numpy()
    y = frame["diabetes"].to_numpy(np.float64)
    x = datasets.numbers(datasets.split("brfss")[0]).to_numpy(np.float32)
    test = np.random.default_rng(42).random(len(y)) < 0.2
    old = Booster(SETTINGS).fit(x[(year == 2017) & ~test], y[(year == 2017) & ~test])
    out = []
    for now in (2017, 2019, 2021, 2023):
        rows = (year == now) & ~test
        fresh = old if now == 2017 else Booster(SETTINGS).fit(x[rows], y[rows])
        asked = (year == now) & test
        for name, model in (("trained on 2017", old), ("trained the same year", fresh)):
            out.append(
                {"year": now, "model": name, "rows": int(asked.sum()), **score(y[asked], model.predict(x[asked]))}
            )
    return out


if __name__ == "__main__":
    questions = list(datasets.split("brfss")[0].columns)
    record = {"skipped": skipped_questions(questions), "old": old_model()}
    file = datasets.DATA.parent / "benchmarks" / "results" / "study.json"
    file.write_text(json.dumps(record, indent=1) + "\n", encoding="utf8", newline="\n")
