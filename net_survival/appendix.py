"""Appendix: the framework comparison, its figure, and the sensitivity tables.

Produces

* Figure A1 -- share of comparisons with at least one crossing, by year and
               framework;
* Table A1  -- the three frameworks on the cross-country pairs.

That is the whole appendix of the manuscript.  Two further sensitivity tables --
to the tail floor and to the age range -- are available behind
``--only sensitivity``; neither is reported in the paper and both need extra
computation.

Run::

    python src/final/appendix.py
    python src/final/appendix.py --only a1
    python src/final/appendix.py --only sensitivity
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import pandas as pd

import paths
import pubstyle as ps

# The curve each framework is compared on, and the colour it is drawn in.
FRAMEWORKS = {
    "life table": ("period_cross_country.csv", ps.BLUE),
    "constant birth": ("period_constant_birth.csv", ps.GREEN),
    "population": ("period_cross_country_population.csv", ps.VERMILLION),
}


def load() -> dict[str, pd.DataFrame]:
    out = {}
    for name, (csv, _) in FRAMEWORKS.items():
        try:
            out[name] = paths.result(csv)
        except SystemExit:
            print(f"  {name}: {csv} not found, skipped")
    return out


# --------------------------------------------------------------------------
# Figure A1
# --------------------------------------------------------------------------

def figure_a1(frames, path):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9), sharey=True)
    for ax, (suffix, label) in zip(axes, [("", "All ages"),
                                          ("_30", "No mortality below age 30")]):
        for name, frame in frames.items():
            colour = FRAMEWORKS[name][1]
            share = (frame.groupby("Year")[f"has_crossing{suffix}"]
                          .mean().mul(100))
            ax.plot(share.index, share.values, color=colour, label=name)
        ax.set_xlabel("Year")
        ax.set_ylim(0, 100)
        ps.panel(ax, "ab"[axes.tolist().index(ax)], label)
    axes[0].set_ylabel("Comparisons with a crossing (%)")
    axes[0].legend(loc="lower left")
    fig.tight_layout(w_pad=2.0)
    return ps.save(fig, path)


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------

COLS = ["n_pairs", "pct_with_crossing", "pct_multiple_crossings",
        "median_first_crossing_age", "mean_gap", "mean_2min_PN",
        "mean_reversal_share", "mean_advantage_regimes", "pearson_r",
        "pct_gap_off_by_over_1y"]


def table_a1():
    paths.rule("TABLE A1  the three frameworks, cross-country pairs")
    t = paths.result("period_framework_summary.csv")
    print(t[["framework", "start_age"] + COLS]
          .to_string(index=False, float_format=lambda v: f"{v:,.3f}"))


def table_sensitivity():
    """Two diagnostics the manuscript does not report; run them only on request.

    Neither table appears in the paper, and both need extra computation:
    the tail-floor scan needs ``compute_results.py --tail-floor-scan``, the age
    range needs ``compute_results.py --max-age 100``.  They are kept because they
    answer "does this choice matter", not because anything in the paper rests on
    them.
    """
    paths.rule("Tail-floor sensitivity (not in the manuscript)")
    try:
        print(paths.result("period_tail_floor_sensitivity.csv")
              .to_string(index=False))
    except SystemExit:
        print("  not computed; rerun with  compute_results.py --tail-floor-scan")

    paths.rule("Age-range sensitivity, 110 against 100+ (not in the manuscript)")
    try:
        main_t = paths.result("period_comparison_summary.csv")
        sens = paths.result("period_comparison_summary.csv", sensitivity=True)
    except SystemExit:
        print("  not computed; rerun with  compute_results.py --max-age 100")
        return
    keep = ["comparison", "pct_with_crossing", "pct_material_crossing",
            "mean_gap", "mean_W1", "mean_2min_PN"]
    joined = (main_t[main_t.start_age == 0][keep]
              .merge(sens[sens.start_age == 0][keep], on="comparison",
                     suffixes=("_110", "_100")))
    print(joined.to_string(index=False, float_format=lambda v: f"{v:,.3f}"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--only", nargs="+",
                        choices=["a1", "tables", "sensitivity"],
                        default=None)
    args = parser.parse_args(argv)
    # "sensitivity" is not in the default set: the manuscript reports Table A1
    # only, and the two sensitivity tables need extra computation.
    wanted = args.only or ["a1", "tables"]

    ps.apply()
    frames = load()

    if "a1" in wanted:
        paths.rule("FIGURE A1  crossing share by year and framework")
        figure_a1(frames, paths.FIGURES / "figureA1_crossing_share.png")
    if "tables" in wanted:
        table_a1()
    if "sensitivity" in wanted:
        table_sensitivity()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
