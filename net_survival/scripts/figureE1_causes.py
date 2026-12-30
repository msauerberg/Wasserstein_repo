"""Figure E1: the two-dimensional extension over age and cause of death.

France against the United States, 2015 to 2019.  Deaths are grouped into cancer,
cardiovascular disease, external causes and a residual category, and the
transport cost is

    M_ij = |x_i - x_j| + lambda * 1{c_i != c_j},

so lambda is the price in years of moving a death between causes.  The figure
plots the one-dimensional (age-only) distance against the two-dimensional one at
several values of lambda, one panel per sex.

Cause-of-death input
--------------------
These data come from the Human Cause-of-Death Database and must be downloaded by
hand from  https://mortality.org/Data/HCD  into  data/  -- see
``download_data.py``.  If they are absent this script says so and exits without
touching anything.

Run::

    python scripts/figureE1_causes.py
"""

from __future__ import annotations

import matplotlib.pyplot as plt

import paths
import pubstyle as ps

HCD_URL = "https://mortality.org/Data/HCD"
SEXES = ["Women", "Men"]


def build(df, lambdas, path):
    # sharey so the two sexes are read on one scale: the whole point of the
    # figure is that the women's distances sit above the men's throughout.
    fig, axes = plt.subplots(len(SEXES), 1, figsize=(9.0, 3.5 * len(SEXES)),
                             sharex=True, sharey=True, squeeze=False)
    years = sorted(df["year"].unique())
    series = ["W1"] + [f"W2d_lambda{lam:g}" for lam in lambdas]

    for i, (ax, sex) in enumerate(zip(axes[:, 0], SEXES)):
        sub = df[df["sex"] == sex].sort_values("year")
        ax.plot(sub["year"], sub["W1"], color=ps.INK, linewidth=2.4,
                marker="o", markersize=4.5, label="Age only (one-dimensional)")
        for k, lam in enumerate(lambdas):
            ax.plot(sub["year"], sub[f"W2d_lambda{lam:g}"],
                    color=ps.SERIES[k % len(ps.SERIES)], marker="o",
                    markersize=4.5,
                    label=f"Age and cause, $\\lambda$ = {lam:g}")
        ax.set_ylabel("Distance (years)")
        ax.set_xticks(years)
        ps.panel(ax, "ab"[i], sex)

    # The x axis runs to 2019, the last year of data; the small margin only keeps
    # the end markers off the spines.
    axes[0, 0].set_xlim(years[0] - 0.15, years[-1] + 0.15)

    # One y axis for both panels, taken from the men's range plus the headroom
    # the legend needs, so the legend clears every line instead of sitting over
    # one.  The women's series are checked to fit inside it.
    men = df[df["sex"] == "Men"][series]
    low, high = float(men.min().min()), float(men.max().max())
    pad = 0.05 * (high - low)
    low, high = low - pad, high + pad
    top = high + 0.62 * (high - low)

    women_max = float(df[df["sex"] == "Women"][series].max().max())
    if women_max > high:
        # Women's distances exceed the men's; the shared axis has to hold them.
        head = top - high
        high = women_max + pad
        top = high + head
    axes[0, 0].set_ylim(low, top)

    lower = axes[-1, 0]
    lower.legend(loc="upper left", ncol=2, columnspacing=1.4,
                 handlelength=1.6, borderaxespad=0.6)
    lower.set_xlabel("Year")
    fig.tight_layout(h_pad=2.0)
    return ps.save(fig, path)


def main() -> int:
    ps.apply()
    paths.rule("FIGURE E1  age and cause of death, France against the USA")
    try:
        df = paths.result("2d_pairs_all_cause.csv")
    except SystemExit:
        print("  The two-dimensional results are missing, which normally means")
        print("  the cause-of-death input has not been downloaded.")
        print(f"  Get it by hand from {HCD_URL} and put the CSV files in")
        print(f"  {paths.DATA}, then run  python scripts/compute_results.py")
        return 1

    df = df[df["framework"] == "life table"]
    lambdas = sorted(float(c.split("lambda")[1]) for c in df.columns
                     if c.startswith("W2d_lambda"))
    print(f"  {len(df)} country-years, lambda in "
          f"{{{', '.join(f'{l:g}' for l in lambdas)}}}")
    # The substantive question is not which sex has the larger distance but which
    # gains more from adding the cause dimension: that is what says whose
    # cause-of-death mix differs more, relative to the difference in age at death.
    top = lambdas[-1]
    for sex in SEXES:
        sub = df[df["sex"] == sex]
        if sub.empty:
            continue
        one, two = sub["W1"].mean(), sub[f"W2d_lambda{top:g}"].mean()
        print(f"  {sex:6s} mean 1D {one:.3f} y   mean 2D (lambda={top:g}) "
              f"{two:.3f} y   increment {two - one:+.3f} y ({100 * (two / one - 1):+.1f}%)")
    build(df, lambdas, paths.FIGURES / "figureE1_causes.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
