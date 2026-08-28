"""Figure 1: the Wasserstein distance, the life expectancy gap, and Z(x).

Two example pairs, one per row.  Japan against the United States (women, 2019)
never cross, so W1 equals the life expectancy gap.  England & Wales against
Iceland (1849) have indistinguishable life expectancies but cross at age 44, so
almost the whole distance is reversal.

Also prints the numbers the manuscript quotes for both pairs, including Lambda
and Psi.

Run::

    python src/final/figure1_mechanism.py
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

import paths
import pubstyle as ps

import lifetable as lt
from hmd_download import load_period_lifetables

# (country, sex, year) keys and the names used in the figure.
NO_CROSS = (("JPN", "Women", 2019), ("USA", "Women", 2019))
CROSS = (("GBRCENW", "Both", 1849), ("ISL", "Both", 1849))
PLAIN = {
    ("JPN", "Women", 2019): "Japan",
    ("USA", "Women", 2019): "United States",
    ("GBRCENW", "Both", 1849): "England & Wales",
    ("ISL", "Both", 1849): "Iceland",
}
COLUMNS = ["Age-at-death distribution $d(x)$",
           "Survivorship function $l(x)$",
           "Crossover indicator $Z(x)$"]

# Where the legend of the d(x) panel goes, by row: upper left for the 2019 pair,
# upper right for the 1849 pair, whose density peaks at age 0 and again in the
# seventies and so fills the left of the panel.
LEGEND_CORNER = ["upper left", "upper right"]

# Where the block of summary statistics goes in the l(x) panel, by row:
# (x, y, ha, va) in axes coordinates.  Lower left for the 2019 pair, whose curves
# stay near one until late; upper right for the 1849 pair, whose curves fall away
# early and leave the top right free.
STATS_CORNER = [(0.03, 0.04, "left", "bottom"),
                (0.97, 0.97, "right", "top")]


def build(index, ages, lx, path):
    fig, axes = plt.subplots(2, 3, figsize=(12.6, 6.8))
    letters = "abcdef"
    rows = []

    for r, pair in enumerate([NO_CROSS, CROSS]):
        ka, kb = pair
        ia, ib = index.get_loc(ka), index.get_loc(kb)
        la, lb = lx[ia], lx[ib]
        # The identity assumes A is the longer-lived member of the pair.
        if lb[1:].sum() > la[1:].sum():
            ka, kb, la, lb = kb, ka, lb, la
        da, db = lt.dx_from_lx(la), lt.dx_from_lx(lb)
        res = lt.compare_survival(ages, la, lb)
        Z = lt.cumulative_hazard_difference(la, lb)
        crossings = lt.sign_change_ages(ages, Z)
        name_a, name_b = PLAIN[ka], PLAIN[kb]

        rows.append({
            "A": name_a, "B": name_b,
            "e0_A": res["ex_A"], "e0_B": res["ex_B"],
            "gap": res["ex_diff"], "W1": res["W1"],
            "two_min_PN": 2 * res["min_PN"],
            "Lambda": res["reversal_share"],
            "Psi": res["advantage_regimes"],
            "n_crossings": res["n_crossings"],
            "crossing_ages": res["crossing_ages"] or "-",
        })

        # Legend and annotation corners are chosen per panel, because what is
        # empty depends on the pair: the 1849 curves put their mass in different
        # places from the 2019 ones.
        legend_corner = LEGEND_CORNER[r]
        stats_x, stats_y, stats_ha, stats_va = STATS_CORNER[r]

        # (a) / (d) the two age-at-death distributions
        ax = axes[r, 0]
        ax.plot(ages, da, color=ps.AHEAD, label=name_a)
        ax.plot(ages, db, color=ps.BEHIND, label=name_b)
        ax.set_ylabel("$d(x)$")
        ax.legend(loc=legend_corner)
        ps.panel(ax, letters[3 * r], COLUMNS[0])

        # (b) / (e) survivorship, shaded by which population is ahead
        ax = axes[r, 1]
        ax.plot(ages, la, color=ps.AHEAD)
        ax.plot(ages, lb, color=ps.BEHIND)
        ax.fill_between(ages, la, lb, where=la >= lb, color=ps.AHEAD,
                        alpha=0.18, linewidth=0, label="$l_A > l_B$")
        ax.fill_between(ages, la, lb, where=la < lb, color=ps.BEHIND,
                        alpha=0.25, linewidth=0, label="$l_A < l_B$")
        ax.set_ylabel("$l(x)$")
        if (la < lb).any():
            ax.legend(loc="lower left")
        ax.text(stats_x, stats_y,
                f"$\\Delta e_0$ = {res['ex_diff']:.2f} y\n"
                f"$W_1$ = {res['W1']:.2f} y\n"
                f"$2\\min(P,N)$ = {2 * res['min_PN']:.2f} y\n"
                f"$\\Lambda$ = {res['reversal_share']:.3f}, "
                f"$\\Psi$ = {res['advantage_regimes']:.2f}",
                transform=ax.transAxes, ha=stats_ha, va=stats_va, fontsize=10,
                color=ps.INK_SOFT, linespacing=1.5)
        ps.panel(ax, letters[3 * r + 1], COLUMNS[1])

        # (c) Z(x): negative wherever A survives B, so a sign change is a crossing
        ax = axes[r, 2]
        ax.axhline(0, color=ps.RULE, linewidth=1.1)
        ax.fill_between(ages, Z, 0, where=Z > 0, color=ps.BEHIND, alpha=0.28,
                        linewidth=0)
        ax.fill_between(ages, Z, 0, where=Z < 0, color=ps.AHEAD, alpha=0.28,
                        linewidth=0)
        ax.plot(ages, Z, color=ps.INK, linewidth=1.8)
        ax.set_ylabel("$Z(x)$")
        for age in crossings:
            ax.axvline(age, color=ps.INK_SOFT, linewidth=1.1,
                       linestyle=(0, (4, 3)), zorder=0)
            ax.annotate(f"age {age}", (age, 0), xytext=(5, 9),
                        textcoords="offset points", fontsize=10, color=ps.INK)
        ax.text(0.03, 0.06,
                "no sign change" if not crossings
                else f"{len(crossings)} sign change"
                     f"{'s' if len(crossings) > 1 else ''}",
                transform=ax.transAxes, fontsize=10, color=ps.INK_SOFT)
        ps.panel(ax, letters[3 * r + 2], COLUMNS[2])

    for ax in axes[1]:
        ax.set_xlabel("Age")
    fig.tight_layout(h_pad=1.8, w_pad=1.6)
    ps.save(fig, path)
    return pd.DataFrame(rows)


def main() -> int:
    ps.apply()
    paths.rule("FIGURE 1  the mechanism in two examples")
    tables = load_period_lifetables()
    index, ages, lx = lt.survivorship_matrix(tables)
    out = build(index, ages, lx, paths.FIGURES / "figure1_mechanism.png")
    print(out.to_string(index=False, float_format=lambda v: f"{v:,.3f}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
