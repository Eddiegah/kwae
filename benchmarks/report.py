"""Turns a results file into the tables of the README: the middle of all rounds, with the fastest and slowest."""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path


def main() -> None:
    file = Path(__file__).parent / "results" / (sys.argv[1] if len(sys.argv) > 1 else "race.json")
    record = json.loads(file.read_text(encoding="utf8"))
    groups: dict[tuple[str, int, str], list[dict]] = {}
    for run in record["runs"]:
        groups.setdefault((run["data"], run["threads"], run["engine"]), []).append(run)
    print(
        "| Data | Threads | Engine | Training (s) | Fastest to slowest | Prediction (s) | Extra memory (MB) | Score |"
    )
    print("|---|---:|---|---:|---:|---:|---:|---:|")
    for (data, threads, engine), runs in sorted(groups.items(), key=lambda item: (item[0][0], -item[0][1])):
        times = sorted(run["train"] for run in runs)
        middle = {key: statistics.median(run[key] for run in runs) for key in ("train", "predict", "memory")}
        score = f"AUC {runs[0]['auc']:.4f}" if "auc" in runs[0] else f"RMSE {runs[0]['rmse']:.4f}"
        print(f"| {data} | {threads} | {engine} | {middle['train']:.2f} | {times[0]:.2f} to {times[-1]:.2f} "
              f"| {middle['predict']:.3f} | {middle['memory'] / 2**20:.0f} | {score} |")  # fmt: skip


if __name__ == "__main__":
    main()
