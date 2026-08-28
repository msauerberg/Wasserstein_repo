"""Figure 3: what crossings cost, in years and as a share of the distance.

Panel (a) plots 2 min(P,N) against the life expectancy gap; panel (b) the same
quantity as a share of W1, which is the reversal share Lambda.  The point of the
figure is the concentration: the two measures diverge exactly where the life
expectancy gap is small.

Also prints the quartile figures the manuscript quotes.

Run::

    python src/final/figure3_penalty.py
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

import paths
import pubstyle as ps

SAMPLE = 9000


def build(df, path):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0))
    point = df.sample(SAMPLE, random_state=0) if len(df) > SAMPLE else df
    gap = point["ex_diff"]

    ax = axes[0]
    ax.scatter(gap, 2 * point["min_PN"], s=7, alpha=0.30, color=ps.BLUE,
               edgecolors="none", rasterized=True)
    ax.set_xlabel("Gap in life expectancy at birth (years)")
    ax.set_ylabel("$2\\min(P,N)$ (years)")
    ps.panel(ax, "a", "In years")

    ax = axes[1]
    ax.scatter(gap, 100 * point["reversal_share"], s=7, alpha=0.30,
               color=ps.VERMILLION, edgecolors="none", rasterized=True)
    # Quartile means make the concentration legible against the scatter.
    edges = df["ex_diff"].quantile([0, .25, .5, .75, 1.0]).to_numpy()
    for lo, hi in zip(edges[:-1], edges[1:]):
        band = df[(df["ex_diff"] >= lo) & (df["ex_diff"] <= hi)]
        ax.plot([lo, hi], [100 * band["reversal_share"].mean()] * 2,
                color=ps.INK, linewidth=2.4, solid_capstyle="butt", zorder=4)
    ax.plot([], [], color=ps.INK, linewidth=2.4, label="quartile mean")
    ax.set_xlabel("Gap in life expectancy at birth (years)")
    ax.set_ylabel("Reversal share $\\Lambda$ (%)")
    ax.legend(loc="upper right")
    ps.panel(ax, "b", "As a share of $W_1$")

    fig.tight_layout(w_pad=2.0)
    return ps.save(fig, path)


def main() -> int:
    ps.apply()
    df = paths.result("period_cross_country.csv")
    paths.rule("FIGURE 3  what crossings cost")
    penalty = 2 * df["min_PN"]
    # Two different "share of the distance" figures, easily conflated:
    # the ratio of the means is 3.2%, the mean of the per-pair ratios is 10.9%.
    # The manuscript's "about 11%" is the second.
    print(f"  mean 2min(P,N) {penalty.mean():.3f} y, mean W1 "
          f"{df['W1'].mean():.2f} y")
    print(f"  ratio of the means         "
          f"{100 * penalty.mean() / df['W1'].mean():5.1f}%")
    print(f"  mean of the per-pair ratios "
          f"{100 * df['reversal_share'].mean():5.1f}%   <- the paper's figure")
    edges = df["ex_diff"].quantile([0, .25, .5, .75, 1.0])
    for i, (lo, hi) in enumerate(zip(edges.iloc[:-1], edges.iloc[1:]), start=1):
        band = df[(df["ex_diff"] >= lo) & (df["ex_diff"] <= hi)]
        print(f"  quartile {i} of the gap ({lo:5.2f}-{hi:5.2f} y): "
              f"Lambda = {100 * band['reversal_share'].mean():6.2f}%")
    build(df, paths.FIGURES / "figure3_penalty.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
