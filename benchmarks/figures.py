"""Draws docs/figures from the results files, for light and dark pages."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
OUT = HERE.parent / "docs" / "figures"
LOOKS = {
    "light": {"paper": "#ffffff", "ink": "#191919", "soft": "#666666", "grid": "#e7e7e7", "axis": "#c2c2c2",
              "colors": ["#257de0", "#f47230", "#00b894"]},
    "dark": {"paper": "#191919", "ink": "#efefef", "soft": "#9c9c9c", "grid": "#303030", "axis": "#474747",
             "colors": ["#338ced", "#e76624", "#00a888"]},
}  # fmt: skip


def save(figure: plt.Figure, name: str, look: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUT / f"{name}_{look}.svg", facecolor=LOOKS[look]["paper"], metadata={"Date": None})
    plt.close(figure)


def quiet(axes: plt.Axes, look: dict) -> None:
    for side in ("top", "right", "left", "bottom"):
        axes.spines[side].set_visible(False)
    axes.set_facecolor(look["paper"])
    axes.tick_params(length=0, colors=look["soft"], labelsize=10)


def race(name: str, look: dict) -> None:
    runs = json.loads((HERE / "results" / "race.json").read_text(encoding="utf8"))["runs"]
    tables = [("brfss", "Diabetes survey", "1.3 million rows"), ("covertype", "Covertype", "0.5 million rows"),
              ("higgs", "Higgs", "0.8 million rows"), ("airlines", "Airline delays", "8 million rows")]  # fmt: skip
    engines = [("kwae", "kwae"), ("lightgbm", "LightGBM"), ("xgboost", "XGBoost")]
    figure, panels = plt.subplots(1, 4, figsize=(11, 3.1))
    figure.subplots_adjust(left=0.085, right=0.965, top=0.62, bottom=0.05, wspace=0.28)
    figure.text(0.01, 0.92, "Training 100 trees, in seconds", color=look["ink"], size=14, weight="bold")
    figure.text(0.01, 0.845, "Shorter is faster. Middle of three rounds, 8 threads, a laptop with 4 cores. "
                "Each table has its own scale.", color=look["soft"], size=10)  # fmt: skip
    for k, (axes, (table, title, rows)) in enumerate(zip(panels, tables)):
        times = [statistics.median(r["train"] for r in runs if (r["data"], r["threads"], r["engine"]) == (table, 8, e))
                 for e, _ in engines]  # fmt: skip
        axes.barh(range(3), times, height=0.52, color=look["colors"])
        for i, seconds in enumerate(times):
            axes.text(seconds + max(times) * 0.03, i, f"{seconds:.1f}", va="center", color=look["ink"], size=11)
        quiet(axes, look)
        axes.set(xlim=(0, max(times) * 1.2), ylim=(2.5, -0.5), xticks=[], yticks=range(3))
        axes.set_yticklabels([label for _, label in engines] if k == 0 else [""] * 3, color=look["ink"], size=11)
        axes.axvline(0, color=look["axis"], linewidth=1)
        axes.text(0, 1.16, title, transform=axes.transAxes, color=look["ink"], size=11, weight="bold")
        axes.text(0, 1.04, rows, transform=axes.transAxes, color=look["soft"], size=9.5)
    save(figure, "race", name)


def skipped(name: str, look: dict) -> None:
    runs = json.loads((HERE / "results" / "study.json").read_text(encoding="utf8"))["skipped"]["by_share"]
    models = [("prepared", "Trained with gaps", 0), ("as is", "Trained as it is", 2), ("filled", "Gaps filled in", 1)]
    shares = sorted({r["share"] for r in runs})
    figure, panels = plt.subplots(1, 2, figsize=(11, 4.3))
    figure.subplots_adjust(left=0.045, right=0.825, top=0.72, bottom=0.12, wspace=0.66)
    figure.text(0.01, 0.94, "What if people skip questions?", color=look["ink"], size=14, weight="bold")
    figure.text(0.01, 0.885, "Diabetes survey, 418,492 people of 2023. Across: share of answers blanked at random.",
                color=look["soft"], size=10)  # fmt: skip
    for axes, key, title in ((panels[0], "predicted", "Average risk the model predicts"),
                             (panels[1], "auc", "How well it ranks people (AUC, higher is better)")):  # fmt: skip
        quiet(axes, look)
        axes.grid(axis="y", color=look["grid"], linewidth=1)
        axes.set_axisbelow(True)
        axes.text(0, 1.06, title, transform=axes.transAxes, color=look["ink"], size=11, weight="bold")
        for model, label, color in models:
            line = [statistics.mean(r[key] for r in runs if r["share"] == s and r["model"] == model) for s in shares]
            axes.plot(shares, line, color=look["colors"][color], linewidth=2, solid_capstyle="round")
            axes.plot(shares[-1], line[-1], "o", color=look["colors"][color], markersize=9, markeredgewidth=2,
                      markeredgecolor=look["paper"], clip_on=False)  # fmt: skip
            nudge = {"as is": 0.0012, "filled": -0.0025}.get(model, 0) * (key == "auc") * 3
            shown = f"{line[-1]:.0%}" if key == "predicted" else f"{line[-1]:.2f}"
            axes.text(shares[-1] + 0.03, line[-1] + nudge, f"{label}, {shown}", va="center", color=look["ink"], size=10)
        axes.set(xlim=(0, 0.8), xticks=shares)
        axes.tick_params(axis="x", pad=8)
        axes.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    actual = runs[0]["actual"]
    panels[0].axhline(actual, color=look["soft"], linewidth=1.5, dashes=(4, 2.7))
    panels[0].text(0.01, actual + 0.003, f"Who really has diabetes: {actual:.1%}", color=look["soft"], size=10)
    panels[0].set(ylim=(0, 0.16), yticks=[0, 0.05, 0.1])
    panels[0].yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    panels[1].set(ylim=(0.65, 0.85), yticks=[0.65, 0.7, 0.75, 0.8, 0.85])
    save(figure, "skipped", name)


if __name__ == "__main__":
    for each, settings in LOOKS.items():
        race(each, settings)
        skipped(each, settings)
