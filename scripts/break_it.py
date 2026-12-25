"""Plants one bug at a time in a copy of the engine. The tests must catch every one of them."""

import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).parent.parent
BUGS = [  # file, right, wrong
    ("reference.py", "g * g / (h + reg_lambda)", "g * g / (h + reg_lambda + 0.01)"),
    ("reference.py", "return -g / (h", "return g / (h"),
    ("reference.py", "for missing_left in (True, False)", "for missing_left in (True,)"),
    ("reference.py", "lh < p.min_child_weight or", "lh <= p.min_child_weight or"),
    ("reference.py", "or rh < p.min_child_weight", ""),
    ("reference.py", "best.gain if best else p.gamma", "best.gain if best else 0.0"),
    ("reference.py", "for b in range(len(cuts))", "for b in range(len(cuts) - 1)"),
    ("reference.py", "mine <= split.bin", "mine < split.bin"),
    ("reference.py", "x < self.threshold[node]", "x <= self.threshold[node]"),
    ("reference.py", "p.learning_rate * leaf_value", "leaf_value"),
    ("reference.py", "[1] - 30)", "[1] - 12)"),
    ("reference.py", "(total_h - whole_h) * unit_h", "total_h * unit_h"),
    ("binning.py", 'side="right"', 'side="left"'),
    ("binning.py", 'wanted, side="left"', 'wanted, side="right"'),
    ("objectives.py", "p * (1.0 - p)", "p"),
    ("objectives.py", "range(1, 14)", "range(1, 9)"),
]


def caught(bug: tuple[str, str, str]) -> bool:
    name, right, wrong = bug
    with tempfile.TemporaryDirectory() as folder:
        for part in ("src", "tests"):
            shutil.copytree(ROOT / part, Path(folder, part), ignore=shutil.ignore_patterns("__pycache__"))
        file = Path(folder, "src", "kwae", name)
        text = file.read_text(encoding="utf8")
        assert text.count(right) == 1, f"{right!r} is in {name} {text.count(right)} times"
        file.write_text(text.replace(right, wrong), encoding="utf8")
        command = [sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider"]
        command += ["--hypothesis-profile", "no-shrink", "tests"]
        environment = {**os.environ, "PYTHONPATH": str(Path(folder, "src"))}
        run = subprocess.run(command, cwd=folder, env=environment, capture_output=True, text=True)
        assert run.returncode in (0, 1), run.stdout + run.stderr
        return run.returncode == 1


if __name__ == "__main__":
    with ThreadPoolExecutor(6) as pool:
        results = list(pool.map(caught, BUGS))
    for (name, right, wrong), found in zip(BUGS, results):
        print("caught" if found else "MISSED", f"{name}: {right}  ->  {wrong or 'nothing'}")
    print(f"{sum(results)} of {len(BUGS)} planted bugs caught")
    sys.exit(not all(results))
