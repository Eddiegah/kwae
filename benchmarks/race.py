"""Runs the race and keeps every single result in benchmarks/results.

race.py                         all tables, 8 threads and 1, three rounds (long: start it and go for a walk)
race.py --data brfss --rounds 1 a quick look
"""

from __future__ import annotations

import argparse
import datetime
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import datasets
import psutil
from worker import ENGINES

HERE = Path(__file__).parent


def environment() -> dict[str, object]:
    battery = psutil.sensors_battery()
    return {
        "date": datetime.date.today().isoformat(),
        "processor": os.environ.get("PROCESSOR_IDENTIFIER") or platform.processor(),
        "cores": psutil.cpu_count(logical=False),
        "threads": os.cpu_count(),
        "memory_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "system": platform.platform(),
        "python": platform.python_version(),
        "on_mains_power": battery is None or battery.power_plugged,
        **{name: importlib.metadata.version(name) for name in ("numpy", "xgboost", "lightgbm")},
    }


def main() -> None:
    ask = argparse.ArgumentParser()
    ask.add_argument("--data", nargs="+", default=list(datasets.SOURCES), choices=list(datasets.SOURCES))
    ask.add_argument("--threads", nargs="+", type=int, default=[os.cpu_count() or 1, 1])
    ask.add_argument("--rounds", type=int, default=3)
    ask.add_argument("--trees", type=int, default=100)
    ask.add_argument("--depth", type=int, default=6)
    ask.add_argument("--bins", type=int, default=255)
    ask.add_argument("--out", default="race.json")
    a = ask.parse_args()
    if missing := [name for name in a.data if not (datasets.DATA / name / "y_test.npy").exists()]:
        sys.exit(f"First: python benchmarks/datasets.py {' '.join(missing)}")
    where = environment()
    if not where["on_mains_power"]:
        sys.exit("On battery the processor slows down. Plug the computer in first.")
    runs: list[dict[str, object]] = []
    path = {**os.environ, "PYTHONPATH": str(HERE.parent / "src")}
    for turn in range(a.rounds):
        for name in a.data:
            for threads in a.threads:
                for k in range(len(ENGINES)):  # another engine begins every round
                    engine = ENGINES[(k + turn) % len(ENGINES)]
                    settings = [str(v) for v in (a.trees, a.depth, a.bins, threads)]
                    busy = psutil.cpu_percent(1)  # what else is this computer doing? Also a moment to cool down
                    command = [sys.executable, str(HERE / "worker.py"), engine, name, *settings]
                    done = subprocess.run(command, capture_output=True, text=True, env=path)
                    if done.returncode:
                        sys.exit(f"{engine} on {name}: {done.stderr[-2000:]}")
                    result = json.loads(done.stdout.splitlines()[-1])
                    run = {
                        "data": name,
                        "engine": engine,
                        "threads": threads,
                        "round": turn,
                        "busy": busy,
                        **result,
                    }
                    runs.append(run)
                    print(time.strftime("%H:%M:%S"), {k: v for k, v in run.items() if k != "parts"}, flush=True)
                    settings_used = {k: getattr(a, k) for k in ("trees", "depth", "bins", "rounds")}
                    record = {"environment": where, "settings": settings_used, "runs": runs}
                    (HERE / "results" / a.out).write_text(
                        json.dumps(record, indent=1) + "\n", encoding="utf8", newline="\n"
                    )


if __name__ == "__main__":
    main()
