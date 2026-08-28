"""Figure 2: how many crossings occur, and at what age the first one falls.

Life table framework only.  In the earlier draft this figure carried all three
frameworks; the main text now presents the life table alone and the framework
comparison lives in the appendix, so the frameworks are dropped here and the two
age ranges become the two panels' contrast instead.

Panel (a) is the distribution of the number of crossings per comparison, panel
(b) the distribution of the age at which the first crossing falls, both for all
ages and under the counterfactual of no mortality below age 30.

Run::

    python src/final/figure2_crossing_profile.py
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

import paths
import pubstyle as ps

MAX_SHOWN = 6            # crossings above this are pooled into "6+"
AGE_MAX = 110
AGE_RANGES = [("", "All ages", ps.BLUE),
              ("_30", "No mortality below age 30", ps.VERMILLION)]


def build(df, path):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9))
    positions = np.arange(MAX_SHOWN + 1)
    width = 0.38

    # (a) number of crossings
    ax = axes[0]
    for k, (suffix, label, colour) in enumerate(AGE_RANGES):
        counts = df[f"n_crossings{suffix}"].clip(upper=MAX_SHOWN)
        share = counts.value_counts(normalize=True).sort_index() * 100
        heights = [share.get(p, 0.0) for p in positions]
        ax.bar(positions + (k - 0.5) * width, heights, width=width * 0.92,
               color=colour, label=label, edgecolor="white", linewidth=0.5)
    ax.set_xticks(positions)
    ax.set_xticklabels([str(p) for p in positions[:-1]] + [f"{MAX_SHOWN}+"])
    ax.set_xlabel("Number of crossings")
    ax.set_ylabel("Share of comparisons (%)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")
    ps.panel(ax, "a", "How often the curves cross")

    # (b) age at the first crossing
    ax = axes[1]
    bins = np.arange(0, AGE_MAX + 6, 5)
    medians = []
    for suffix, label, colour in AGE_RANGES:
        values = df[f"first_crossing_age{suffix}"].dropna()
        ax.hist(values, bins=bins, density=True, histtype="stepfilled",
                alpha=0.35, color=colour, linewidth=0)
        ax.hist(values, bins=bins, density=True, histtype="step",
                linewidth=2.0, color=colour, label=label)
        medians.append((values.median(), colour))
    # Annotated only once both histograms are in, so the labels share a height
    # instead of tracking whatever the y-limit happened to be mid-loop.
    for i, (median, colour) in enumerate(medians):
        ax.axvline(median, color=colour, linewidth=1.4, linestyle=(0, (4, 3)))
        ax.annotate(f"median {median:.0f}", xy=(median, 0.62 - 0.09 * i),
                    xycoords=("data", "axes fraction"),
                    xytext=(5, 0), textcoords="offset points",
                    fontsize=10, color=colour, va="center")
    ax.set_xlim(0, AGE_MAX)
    ax.set_xlabel("Age at the first crossing")
    ax.set_ylabel("Density")
    # Upper right: the 30+ counterfactual piles up against age 30 and fills the
    # left of the panel.
    ax.legend(loc="upper right")
    ps.panel(ax, "b", "Where the first crossing falls")

    fig.tight_layout(w_pad=2.0)
    return ps.save(fig, path)


def main() -> int:
    ps.apply()
    df = paths.result("period_cross_country.csv")
    paths.rule("FIGURE 2  crossing profile, life table framework")
    print(f"  {len(df):,} cross-country comparisons, 1990-2020")
    for suffix, label, _ in AGE_RANGES:
        n = df[f"n_crossings{suffix}"]
        first = df[f"first_crossing_age{suffix}"].dropna()
        print(f"  {label:28s} "
              f"none {100 * (n == 0).mean():5.1f}%   "
              f"one {100 * (n == 1).mean():5.1f}%   "
              f">1 {100 * (n > 1).mean():5.1f}%   "
              f"max {int(n.max()):2d}   "
              f"median first age {first.median():.0f}")
    build(df, paths.FIGURES / "figure2_crossing_profile.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
