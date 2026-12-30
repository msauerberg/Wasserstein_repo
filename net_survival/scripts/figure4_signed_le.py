"""Figure 4: W1 decomposed as a sign-weighted life expectancy gap.

Panel (a): for one example pair, the exact contributions of each age to the
life expectancy gap and to W1 (Result 3).  Where the two lines part, the life
expectancy gap cancels what W1 counts.
Panel (b): remaining life expectancy e(x) and its sign-weighted counterpart
e~(x) for the longer-lived member of the pair.  Beyond the last
crossing e~(x) = +e(x) or -e(x), depending on which population is ahead there.
Panel (c): across all cross-country pairs with Lambda > 0.05, the mean
contribution of each age band to the gap, to W1 and to 2 min(P,N).

Run::

    python scripts/figure4_signed_le.py
    python scripts/figure4_signed_le.py --example "Spain vs Korea, men 2019"
"""

from __future__ import annotations

import argparse
import sys

import matplotlib.pyplot as plt
import numpy as np

import paths
import pubstyle as ps

DEFAULT_EXAMPLE = "USA vs Czechia, men 2019"
QUANTITIES = [("gap", "$\\Delta e_0$", ps.BLUE),
              ("W1", "$W_1$", ps.VERMILLION),
              ("2min(P,N)", "$2\\min(P,N)$", ps.GREEN)]


def build(by_age, crossing, example, path):
    ex = by_age[by_age["example"] == example]
    if ex.empty:
        raise SystemExit(f"example {example!r} not in signed_examples_by_age.csv; "
                         f"available: {sorted(by_age['example'].unique())}")
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.0))
    crossings = ex["age"][np.r_[False, np.diff(ex["sigma"].to_numpy()) != 0]]

    ax = axes[0]
    ax.axhline(0, color=ps.RULE, linewidth=1.0)
    ax.plot(ex["age"], ex["Ce"], color=ps.BLUE, label="to $\\Delta e_0$, $C^e(x)$")
    ax.plot(ex["age"], ex["CW"], color=ps.VERMILLION, label="to $W_1$, $C^W(x)$")
    for age in crossings:
        ax.axvline(age, color=ps.INK_SOFT, linewidth=1.0, linestyle=(0, (4, 3)))
    ax.set_xlabel("Age")
    ax.set_ylabel("Contribution (years)")
    ax.legend(loc="upper right")
    ps.panel(ax, "a", "Contributions by age")

    ax = axes[1]
    ax.axhline(0, color=ps.RULE, linewidth=1.0)
    ax.plot(ex["age"], ex["e_A"], color=ps.INK, label="$e_A(x)$")
    ax.plot(ex["age"], ex["etilde_A"], color=ps.VERMILLION,
            label="$e_A^{s}(x)$")
    for age in crossings:
        ax.axvline(age, color=ps.INK_SOFT, linewidth=1.0, linestyle=(0, (4, 3)))
    ax.set_xlabel("Age")
    ax.set_ylabel("Years")
    ax.legend(loc="upper right")
    ps.panel(ax, "b", "Remaining life expectancy")

    ax = axes[2]
    sub = crossing[crossing["comparison"] == "cross-country"]
    bands = list(dict.fromkeys(sub["age_band"]))
    x = np.arange(len(bands))
    width = 0.27
    for k, (quantity, label, colour) in enumerate(QUANTITIES):
        values = [float(sub[(sub["age_band"] == b) & (sub["quantity"] == quantity)]
                        ["mean_contribution"].iloc[0]) for b in bands]
        ax.bar(x + (k - 1) * width, values, width=width * 0.92, color=colour,
               label=label)
    ax.axhline(0, color=ps.RULE, linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(bands)
    ax.set_xlabel("Age band")
    ax.set_ylabel("Mean contribution (years)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="best")
    n = int(sub["n_pairs"].iloc[0]) if len(sub) else 0
    ps.panel(ax, "c", f"Cross-country pairs with $\\Lambda > 0.05$ (n = {n:,})")

    fig.tight_layout(w_pad=2.0)
    return ps.save(fig, path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--example", default=DEFAULT_EXAMPLE)
    # make_all_figures.py calls main() without arguments; do not read its
    # command line in that case.
    args = parser.parse_args(argv if argv is not None else [])

    ps.apply()
    paths.rule("FIGURE 4  W1 as a sign-weighted life expectancy gap")
    by_age = paths.result("signed_examples_by_age.csv")
    crossing = paths.result("signed_crossing_by_age.csv")
    build(by_age, crossing, args.example,
          paths.FIGURES / "figure4_signed_le.png")

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
