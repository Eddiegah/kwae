"""Plants one bug at a time in a copy of the project. The tests must catch every one of them.

`break_it.py` plants all of them, `break_it.py cpp` or `break_it.py py` one kind.
"""

import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from build import build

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
    ("reference.py", "[1]) - 30", "[1]) - 12"),
    ("reference.py", "(total_h - whole_h) * unit_h", "total_h * unit_h"),
    ("binning.py", 'side="right"', 'side="left"'),
    ("binning.py", 'wanted, side="left"', 'wanted, side="right"'),
    ("objectives.py", "p * (1.0 - p)", "p"),
    ("storage.py", 'f["left"][split] <= place[split]', 'f["left"][split] < place[split]'),
    ("storage.py", 'f["right"][split] >= np.repeat', 'f["right"][split] > np.repeat'),
    ("storage.py", 'np.any(f["feature"] >= model.n_features)', "False"),
    ("booster.py", '/ f["cover"][a]', '/ f["cover"][a:b].sum()'),
    ("objectives.py", "range(1, 14)", "range(1, 9)"),
    ("engine.cpp", "if (gain > best.gain)", "if (gain >= best.gain)"),
    ("engine.cpp", "raw & top ? ~raw : raw | top", "raw | top"),
    ("engine.cpp", "(missing == Sum{} ? 1 : 2)", "1"),
    ("engine.cpp", "if (b && histogram[b] == Sum{})", "if (histogram[b] == Sum{})"),
    ("engine.cpp", "!(v >= at->threshold)", "v < at->threshold"),
    ("engine.cpp", "for (const Sum* extra : p.extra)", "for (const Sum* extra : std::vector<Sum*>{})"),
    (
        "engine.cpp",
        "right_to += parts[i].end - parts[i].begin - parts[i].left;",
        "right_to += parts[i].left;",
    ),
    (
        "engine.cpp",
        "Sum* parent = std::exchange(small->histogram, nullptr);",
        "Sum* parent = small->histogram;",
    ),
    ("engine.cpp", "total * r + kTerms.of[i]", "std::fma(total, r, kTerms.of[i])"),
    ("engine.cpp", "if (s.taken[w] & mine[w]) return false;", ""),
    ("engine.cpp", "(path[i].known - path[i].unknown) * value_[node]", "path[i].known * value_[node]"),
    ("engine.cpp", "if (path[i].feature != feature_[node]) continue;", "continue;"),
    (
        "engine.cpp",
        "before_unknown * cover_[other] / cover_[node], 0.0,",
        "before_unknown * cover_[other] / cover_[node], 1.0,",
    ),
    ("engine.cpp", "whole[b] = histogram[b - (b > common)];", "whole[b] = histogram[b - (b >= common + 2)];"),
    (
        "engine.cpp",
        "by_bin(node.best, value_of(left), value_of(right))",
        "by_bin(node.best, value_of(right), value_of(left))",
    ),
    ("engine.cpp", "(k * sorted.size() + max_bins - 1) / max_bins - 1]", "k * sorted.size() / max_bins]"),
]


def caught(bug: tuple[str, str, str]) -> bool:
    name, right, wrong = bug
    cpp = name.endswith(".cpp")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        for part in ("src", "tests"):
            leave = shutil.ignore_patterns("__pycache__", *(["*.pyd", "*.so"] if cpp else []))
            shutil.copytree(ROOT / part, Path(folder, part), ignore=leave)
        for part in ("CMakeLists.txt", "pyproject.toml"):
            shutil.copy(ROOT / part, folder)
        file = Path(folder, "src", "cpp" if cpp else "kwae", name)
        text = file.read_text(encoding="utf8")
        assert text.count(right) == 1, f"{right!r} is in {name} {text.count(right)} times"
        file.write_text(text.replace(right, wrong), encoding="utf8")
        if cpp:
            build(Path(folder))
        command = [sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider"]
        command += [
            "--hypothesis-profile",
            "no-shrink",
            *(["tests/test_engine.py", "tests/test_explain.py"] if cpp else ["tests"]),
        ]
        run = subprocess.run(command, cwd=folder, capture_output=True, text=True, timeout=600)
        # 0: all passed. 1: a test failed. 2 to 5: pytest itself could not start. Anything else is a crash: the engine
        # ran off into memory that is not its own, and that is also a way to be caught.
        assert run.returncode not in (2, 3, 4, 5), run.stdout + run.stderr
        return run.returncode != 0


if __name__ == "__main__":
    kind = "." + sys.argv[1] if len(sys.argv) > 1 else ""
    bugs = [bug for bug in BUGS if bug[0].endswith(kind)]
    results = []
    with ThreadPoolExecutor(5) as pool:
        for (name, right, wrong), found in zip(bugs, pool.map(caught, bugs)):
            results.append(found)
            print("caught" if found else "MISSED", f"{name}: {right}  ->  {wrong or 'nothing'}", flush=True)
    print(f"{sum(results)} of {len(bugs)} planted bugs caught")
    sys.exit(not all(results))
