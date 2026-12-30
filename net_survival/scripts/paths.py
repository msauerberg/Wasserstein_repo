"""Shared locations and loaders for the scripts that reproduce the paper.

Importing this module also puts ``src/``, where the analysis library lives, on
the import path.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LIB = ROOT / "src"
DATA = ROOT / "data"
RESULTS = ROOT / "results"
FIGURES = ROOT / "latex" / "figures_final"
PAPER = ROOT / "latex" / "wasserstein_mortality.tex"

if str(LIB) not in sys.path:
    sys.path.insert(0, str(LIB))


def result(name: str) -> pd.DataFrame:
    """Read one result table, with a clear error if the analysis has not run."""
    path = RESULTS / name
    if not path.exists():
        raise SystemExit(f"{path} is missing.\n"
                         f"Run  python scripts/compute_results.py")
    return pd.read_csv(path)


def rule(text: str) -> None:
    print("\n" + "=" * 74 + f"\n{text}\n" + "=" * 74)
