"""Build every figure of the paper into ``latex/figures_final/``.

File numbers are the figure numbers of the paper.  The scripts read the tables
written by ``compute_results.py``, so a figure cannot disagree with a table.

Run::

    python scripts/make_all_figures.py
    python scripts/make_all_figures.py --only 4 C1
"""

from __future__ import annotations

import argparse
import importlib

import paths

SCRIPTS = {
    "1": "figure1_mechanism",
    "2": "figure2_crossing_profile",
    "3": "figure3_penalty",
    "4": "figure4_signed_le",
    "C1": "figureC1_crossing_share",
    "D1": "figureD1_other_measures",
    "E1": "figureE1_causes",
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--only", nargs="+", choices=list(SCRIPTS), default=None,
                        help="build only these figures")
    args = parser.parse_args(argv)

    failed = [SCRIPTS[key] for key in (args.only or SCRIPTS)
              if importlib.import_module(SCRIPTS[key]).main()]

    paths.rule("Figures written")
    for png in sorted(paths.FIGURES.glob("*.png")):
        print(f"  {png.relative_to(paths.ROOT)}  "
              f"({png.stat().st_size / 1e3:,.0f} kB)")
    if failed:
        print("\nnot built: " + ", ".join(failed))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
