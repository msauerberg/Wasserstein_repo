"""Figure 5: the two decompositions applied to mortality improvement over time.

Left column: W1 split into shift and dispersion.  Right column: W2 squared split
into location, size and shape.  One row per sex, stacked shares by period, for
the within-country comparisons.

The finding is a trend: mortality improvement has become steadily more of a
translation of the whole age-at-death distribution and less of a compression.

Run::

    python src/final/figure5_decompositions.py
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

import paths
import pubstyle as ps

W1_PARTS = [("shift_share", "shift", ps.BLUE),
            ("dispersion_share", "dispersion", ps.GOLD)]
W2_PARTS = [("location_share", "location", ps.BLUE),
            ("size_share", "size", ps.GOLD),
            ("shape_share", "shape", ps.GREEN)]
SEXES = ["Women", "Men"]


def build(df, path):
    fig, axes = plt.subplots(len(SEXES), 2, figsize=(9.8, 3.6 * len(SEXES)),
                             sharex=True, sharey=True, squeeze=False)
    periods = sorted(df["Period"].unique())
    x = np.arange(len(periods))
    letters = "abcd"

    for i, sex in enumerate(SEXES):
        sub = df[df["Sex"] == sex]
        for j, (parts, name) in enumerate([(W1_PARTS, "$W_1$"),
                                           (W2_PARTS, "$W_2^2$")]):
            ax = axes[i][j]
            bottom = np.zeros(len(periods))
            for col, label, colour in parts:
                share = np.array([100 * sub[sub["Period"] == p][col].mean()
                                  for p in periods])
                ax.bar(x, share, bottom=bottom, width=0.62, color=colour,
                       label=label, edgecolor="white", linewidth=0.6)
                for xi, (b, s) in enumerate(zip(bottom, share)):
                    if s > 7:
                        ax.text(xi, b + s / 2, f"{s:.0f}", ha="center",
                                va="center", fontsize=10, color="white")
                bottom += share
            ax.set_xticks(x)
            ax.set_xticklabels(periods)
            ax.set_ylim(0, 100)
            ax.grid(axis="x", visible=False)
            ps.panel(ax, letters[2 * i + j], f"{sex}, {name}")
            if i == 0:
                ax.legend(loc="upper center", ncol=len(parts),
                          bbox_to_anchor=(0.5, -0.10 if len(SEXES) == 1 else 1.30))
    for ax in axes[:, 0]:
        ax.set_ylabel("Share of the distance (%)")
    for ax in axes[-1]:
        ax.set_xlabel("Period")
    fig.tight_layout(h_pad=2.4, w_pad=1.8)
    return ps.save(fig, path)


def main() -> int:
    ps.apply()
    paths.rule("FIGURE 5  the two decompositions, within-country improvement")
    df = paths.result("decomposition_within_country.csv")
    for period in sorted(df["Period"].unique()):
        sub = df[df["Period"] == period]
        print(f"  {period}: shift {100 * sub['shift_share'].mean():5.1f}%   "
              f"location {100 * sub['location_share'].mean():5.1f}%   "
              f"(n = {len(sub)})")
    build(df, paths.FIGURES / "figure5_decompositions.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
