"""Build every figure of the final manuscript and print every number it quotes.

Each figure has its own script; this runs them all in order and writes the PNGs
to ``latex/figures_final/``.  Nothing here computes results -- the figures read
the tables written by ``compute_results.py``, so a figure cannot disagree with a
table.

Run::

    python src/final/make_all_figures.py
    python src/final/make_all_figures.py --only 2 A     # Figure 2 and the appendix
"""

from __future__ import annotations

import argparse
import importlib

import paths

SCRIPTS = {
    "1": "figure1_mechanism",
    "2": "figure2_crossing_profile",
    "3": "figure3_penalty",
    "4": "figure4_other_measures",
    "5": "figure5_decompositions",
    "6": "figure6_causes",
    "A": "appendix",
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--only", nargs="+", choices=list(SCRIPTS), default=None,
                        help="build only these figures")
    args = parser.parse_args(argv)

    failed = []
    for key in (args.only or SCRIPTS):
        module = importlib.import_module(SCRIPTS[key])
        status = module.main()
        if status:
            failed.append(SCRIPTS[key])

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
