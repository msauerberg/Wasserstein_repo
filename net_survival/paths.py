"""Shared locations and loaders for the final-manuscript scripts.

Keeps every script free of path arithmetic and of assumptions about where the
analysis output lives.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent

# Two layouts are supported.
#
# In the repository this file sits at src/final/, the analysis library at src/,
# and data, results and latex at the repository root.  There is exactly one copy
# of the library, so the manuscript's numbers and the library's own self-tests
# cannot drift apart.
#
# In a published bundle the library travels along in ./lib and everything is
# relative to the bundle root, so the folder reproduces the paper on its own.
# `make_standalone.py` builds that layout; `--check` verifies it.
STANDALONE = (HERE / "lib").is_dir()

if STANDALONE:
    ROOT = HERE
    LIB = HERE / "lib"
else:
    ROOT = HERE.parents[1]
    LIB = HERE.parents[0]

DATA = ROOT / "data"
RESULTS = ROOT / "results"
RESULTS_100 = RESULTS / "max_age_100"       # the age-range sensitivity analysis
FIGURES = (ROOT / "figures" if STANDALONE else ROOT / "latex" / "figures_final")

if str(LIB) not in sys.path:
    sys.path.insert(0, str(LIB))

# The analysis modules resolve their own data and results directories from their
# file location, which differs between the two layouts.  Point them at the ones
# above so both layouts write to the same place relative to their root.
def _retarget() -> None:
    import importlib

    for name, attrs in [
        ("hmd_download", {"ROOT": ROOT, "DATA_DIR": DATA}),
        ("analysis_1d_period", {"ROOT": ROOT, "RESULTS": RESULTS,
                                "PLOTS": ROOT / "plots"}),
        ("analysis_decomposition", {"ROOT": ROOT, "RESULTS": RESULTS,
                                    "PLOTS": ROOT / "plots"}),
        ("analysis_2d", {"ROOT": ROOT, "RESULTS": RESULTS,
                         "PLOTS": ROOT / "plots"}),
    ]:
        try:
            module = importlib.import_module(name)
        except ImportError:
            continue
        for attr, value in attrs.items():
            if hasattr(module, attr):
                setattr(module, attr, value)
        # File constants derived from DATA_DIR have to follow it.
        for attr in dir(module):
            if attr.endswith("_FILE"):
                old = getattr(module, attr)
                if isinstance(old, Path):
                    setattr(module, attr, DATA / old.name)


_retarget()


def cmd(script: str) -> str:
    """How to invoke one of these scripts in whichever layout is in use."""
    return f"python {script}" if STANDALONE else f"python src/final/{script}"


def result(name: str, sensitivity: bool = False) -> pd.DataFrame:
    """Read one result table, with a clear error if the analysis has not run."""
    base = RESULTS_100 if sensitivity else RESULTS
    path = base / name
    if not path.exists():
        raise SystemExit(
            f"{path} is missing.\n"
            f"Run  {cmd('compute_results.py')}"
            + ("  --max-age 100" if sensitivity else "")
        )
    return pd.read_csv(path)


def rule(text: str) -> None:
    print("\n" + "=" * 74 + f"\n{text}\n" + "=" * 74)
