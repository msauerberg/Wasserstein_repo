"""Figure C1: share of comparisons with a crossing, by year and framework.

Also prints Table C1, the three frameworks on the cross-country pairs.

Run::

    python scripts/figureC1_crossing_share.py
"""

from __future__ import annotations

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


def build(frames, path):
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


COLS = ["n_pairs", "pct_with_crossing", "pct_multiple_crossings",
        "median_first_crossing_age", "mean_gap", "mean_2min_PN", "pearson_r",
        "pct_gap_off_by_over_1y"]


def main() -> int:
    ps.apply()
    paths.rule("FIGURE C1  crossing share by year and framework")
    build(load(), paths.FIGURES / "figureC1_crossing_share.png")
    paths.rule("TABLE C1  the three frameworks, cross-country pairs")
    t = paths.result("period_framework_summary.csv")
    print(t[["framework", "start_age"] + COLS]
          .to_string(index=False, float_format=lambda v: f"{v:,.3f}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
