"""Decomposing the distance between two age-at-death distributions.

The other scripts ask *how big* the distance between two populations is, and
whether it agrees with the life-expectancy gap.  This one asks *what the
distance is made of*, using two decompositions that answer that question in
different currencies.

**W1: shift versus dispersion.**  Writing ``delta(p) = Q_A(p) - Q_B(p)`` for the
difference of the quantile functions, ``W1`` is the integral of ``|delta|``.
Pair each level ``p`` with its mirror ``1 - p``.  Where ``delta(p)`` and
``delta(1-p)`` have the same sign, both tails have moved the same way and the
common part is a pure **shift** -- the whole schedule of deaths sits later or
earlier.  Where they have opposite signs, the tails have moved apart or
together, which is **dispersion** -- deaths becoming more or less concentrated
in age.  The two add up to ``W1`` exactly.

**W2 squared: location, size and shape.**  Following the ``waddR``
formulation, with ``d^2 = int |Q_A(u) - Q_B(u)|^2 du``:

    d^2 = (mu_A - mu_B)^2  +  (sigma_A - sigma_B)^2  +  2 sigma_A sigma_B (1 - rho)
          '--- location ---'    '------ size ------'    '------- shape -------'

where ``rho`` is the Pearson correlation of the quantile-quantile plot.
*Location* is the gap in mean age at death, *size* the gap in its standard
deviation, and *shape* whatever survives once means and spreads are matched.

The two decompositions do **not** agree, and are not meant to.  ``W1``
integrates ``|delta|``; ``W2^2`` integrates ``delta^2``, so a year of difference
far out in a tail counts for much more than a year near the middle.  The same
pair of populations can therefore look shift-dominated under ``W1`` and
shape-dominated under ``W2^2``.  Reporting both is the point of this script.

Three sets of comparisons are produced:

1.  **Within a country, across a period** -- the same population at two dates,
    i.e. mortality improvement.
2.  **Between countries in the same year** -- comparable with the other 1D
    analyses in this repo.
3.  **Women against men** in the same country and year.

Run::

    python src/analysis_decomposition.py
    python src/analysis_decomposition.py --periods 1960-1980 1980-2000 2000-2019
    python src/analysis_decomposition.py --quick
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

import lifetable as lt
import vizstyle as vs
from hmd_download import REDUNDANT_POPULATIONS, load_period_lifetables

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PLOTS = ROOT / "plots"

DEFAULT_PERIODS = ["1960-1980", "1980-2000", "2000-2019"]
DEFAULT_YEARS = [1960, 1980, 2000, 2019]
DEFAULT_SEX_YEARS = [1960, 1970, 1980, 1990, 2000, 2010]

# Component names, in the order they are stacked.  Colours come from the
# categorical slots in vizstyle, assigned by position and never cycled.
W1_PARTS = ["shift", "dispersion"]
W2_PARTS = ["location", "size", "shape"]
PART_COLORS = {
    "shift": vs.SERIES[0], "dispersion": vs.SERIES[1],
    "location": vs.SERIES[0], "size": vs.SERIES[1], "shape": vs.SERIES[2],
}


# --------------------------------------------------------------------------
# One comparison
# --------------------------------------------------------------------------

def decompose_pair(ages: np.ndarray, lx_a: np.ndarray, lx_b: np.ndarray,
                   n_levels: int = 1000) -> dict:
    """Both decompositions for one pair, with A the longer-lived population.

    Returns a flat dict; ``swapped`` says whether the inputs were exchanged to
    put the higher life expectancy in position A, so that ``delta_e0 >= 0``.
    """
    swapped = lx_b[1:].sum() > lx_a[1:].sum()
    if swapped:
        lx_a, lx_b = lx_b, lx_a

    e0_a = float(lx_a[1:].sum()) + 0.5
    e0_b = float(lx_b[1:].sum()) + 0.5
    dx_a = lt.dx_from_lx(lx_a)
    dx_b = lt.dx_from_lx(lx_b)

    out = {
        "swapped": bool(swapped),
        "e0_A": e0_a,
        "e0_B": e0_b,
        "delta_e0": e0_a - e0_b,
        # Exact W1: the area between the two survivorship curves.
        "W1": float(np.sum(np.abs(lx_a - lx_b))),
    }
    out.update(lt.w1_shift_dispersion(dx_a, dx_b, ages))
    out.update(lt.w2_squared_decomposition(dx_a, dx_b, ages, n_levels=n_levels))
    return out


def _record(meta: dict, result: dict) -> dict:
    return {**meta, **result}


# --------------------------------------------------------------------------
# The three comparison sets
# --------------------------------------------------------------------------

def within_country(index, ages, lx, periods: list[tuple[int, int]],
                   n_levels: int) -> pd.DataFrame:
    """The same country and sex at two dates."""
    lookup = {key: row for row, key in enumerate(index)}
    records = []
    for year_from, year_to in periods:
        label = f"{year_from}-{year_to}"
        for country, sex, year in index:
            if year != year_from:
                continue
            other = (country, sex, year_to)
            if other not in lookup:
                continue
            res = decompose_pair(ages, lx[lookup[(country, sex, year)]],
                                 lx[lookup[other]], n_levels)
            # A is the longer-lived member of the pair.  The curves went in as
            # (early, late), so `swapped` means the later year won and A is the
            # later year; without a swap A is the earlier one.  Label them that
            # way round, so Year_A always names the year e0_A belongs to.
            early, late = year_from, year_to
            records.append(_record({
                "comparison": "within country over time",
                "Period": label,
                "Country": country,
                "Sex": sex,
                "Year_A": late if res["swapped"] else early,
                "Year_B": early if res["swapped"] else late,
            }, res))
    return pd.DataFrame(records)


def between_countries(index, ages, lx, years: list[int],
                      n_levels: int) -> pd.DataFrame:
    """All country pairs within a year and sex."""
    keys = list(index)
    rows = np.flatnonzero(np.isin(index.get_level_values("Year"), years))
    if len(rows) == 0:
        return pd.DataFrame()
    pairs = lt.pairs_within_group(index[rows])
    records = []
    for ia, ib in pairs:
        ra, rb = rows[ia], rows[ib]
        res = decompose_pair(ages, lx[ra], lx[rb], n_levels)
        key_a, key_b = keys[ra], keys[rb]
        if res["swapped"]:
            key_a, key_b = key_b, key_a
        records.append(_record({
            "comparison": "between countries",
            "Country_A": key_a[0],
            "Country_B": key_b[0],
            "Sex": key_a[1],
            "Year": key_a[2],
        }, res))
    return pd.DataFrame(records)


def sex_gap(index, ages, lx, years: list[int], n_levels: int) -> pd.DataFrame:
    """Women against men in the same country and year."""
    lookup = {key: row for row, key in enumerate(index)}
    records = []
    for country, sex, year in index:
        if sex != "Women" or year not in years:
            continue
        male = (country, "Men", year)
        if male not in lookup:
            continue
        res = decompose_pair(ages, lx[lookup[(country, sex, year)]],
                             lx[lookup[male]], n_levels)
        records.append(_record({
            "comparison": "women vs men",
            "Country": country,
            "Year": year,
            "longer_lived": "Men" if res["swapped"] else "Women",
        }, res))
    return pd.DataFrame(records)


# --------------------------------------------------------------------------
# Summaries
# --------------------------------------------------------------------------

def share_summary(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    """Mean absolute components and mean relative shares, per group."""
    if df.empty:
        return pd.DataFrame()
    agg = {
        "n_pairs": ("W1", "size"),
        "mean_delta_e0": ("delta_e0", "mean"),
        "mean_W1": ("W1", "mean"),
        "mean_W2": ("W2", "mean"),
        "mean_W2_squared": ("W2_squared", "mean"),
        "mean_rho_qq": ("rho_qq", "mean"),
    }
    for part in W1_PARTS + W2_PARTS:
        agg[f"mean_{part}"] = (part, "mean")
        agg[f"share_{part}_pct"] = (f"{part}_share", lambda s: 100 * s.mean())
    return df.groupby(group_cols, dropna=False).agg(**agg).reset_index()


def identity_check(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Both decompositions must reproduce their distance exactly."""
    rows = []
    for name, df in frames.items():
        if df.empty:
            continue
        rows.append({
            "comparison": name,
            "n_pairs": len(df),
            "max_abs_W1_residual": df["W1_residual"].abs().max(),
            "max_abs_W2sq_residual": df["W2_squared_residual"].abs().max(),
            # The quantile integral must also match the area between the l(x)
            # curves, which is how the rest of the repo computes W1.
            "max_abs_W1_route_gap": (df["W1_quantile"] - df["W1"]).abs().max(),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------

def _stacked_shares(ax, df: pd.DataFrame, x_col: str, parts: list[str],
                    order: list | None = None) -> None:
    """Stacked bars of mean relative contributions, normalised to 100%."""
    groups = order if order is not None else sorted(df[x_col].unique())
    positions = np.arange(len(groups))
    bottom = np.zeros(len(groups))
    counts = [int((df[x_col] == g).sum()) for g in groups]
    for part in parts:
        heights = np.array([
            100 * df.loc[df[x_col] == g, f"{part}_share"].mean()
            if (df[x_col] == g).any() else 0.0
            for g in groups
        ])
        ax.bar(positions, heights, bottom=bottom, width=0.62,
               color=PART_COLORS[part], label=part,
               edgecolor=vs.SURFACE, linewidth=1.5)
        for pos, height, base in zip(positions, heights, bottom):
            if height >= 8:
                ax.text(pos, base + height / 2, f"{height:.0f}%",
                        ha="center", va="center", fontsize=9, color="white",
                        fontweight="semibold")
        bottom = bottom + heights
    for pos, n in zip(positions, counts):
        ax.text(pos, 101.5, f"n = {n:,}", ha="center", va="bottom", fontsize=8,
                color=vs.INK_MUTED)
    ax.set_xticks(positions)
    ax.set_xticklabels([str(g) for g in groups])
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(axis="x", visible=False)


def _part_legend(ax, parts: list[str]) -> None:
    """Legend below the axes, with solid swatches (no white stacking edge)."""
    handles = [Patch(facecolor=PART_COLORS[p], edgecolor="none", label=p)
               for p in parts]
    ax.legend(handles=handles, loc="upper center", ncol=len(parts),
              bbox_to_anchor=(0.5, -0.13), fontsize=9)


def plot_both_decompositions(df: pd.DataFrame, x_col: str, path: Path,
                             title: str, order: list | None = None,
                             row_col: str = "Sex") -> None:
    """W1 next to W2 squared, one row per sex."""
    rows = [r for r in ("Women", "Men") if r in set(df[row_col])]
    rows = rows or [None]
    fig, axes = plt.subplots(len(rows), 2, figsize=(11, 3.9 * len(rows)),
                             squeeze=False, sharey=True)
    for i, row in enumerate(rows):
        sub = df if row is None else df[df[row_col] == row]
        for j, (parts, name) in enumerate([(W1_PARTS, "$W_1$"),
                                           (W2_PARTS, "$W_2^2$")]):
            ax = axes[i][j]
            _stacked_shares(ax, sub, x_col, parts, order)
            heading = name if row is None else f"{row} — {name}"
            ax.set_title(heading)
            if i == len(rows) - 1:
                ax.set_xlabel(x_col)
                _part_legend(ax, parts)
        axes[i][0].set_ylabel("Mean share of the distance")
    vs.suptitle(fig, title)
    fig.tight_layout()
    vs.savefig(fig, path)


def plot_metric_disagreement(df: pd.DataFrame, path: Path) -> None:
    """Where the two decompositions tell different stories."""
    frame = pd.DataFrame({
        "shift": 100 * df["shift_share"],
        "location": 100 * df["location_share"],
        "W1": df["W1"],
        "rho": df["rho_qq"],
    }).dropna()
    point = frame.sample(8000, random_state=0) if len(frame) > 8000 else frame

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    axes[0].scatter(point["shift"], point["location"], s=9, alpha=0.35,
                    color=vs.SERIES[0], edgecolors="none", rasterized=True)
    axes[0].plot([0, 100], [0, 100], color=vs.INK_MUTED, linewidth=1.2,
                 linestyle=(0, (4, 3)))
    axes[0].set_xlabel(r"shift share of $W_1$ (%)")
    axes[0].set_ylabel(r"location share of $W_2^2$ (%)")
    axes[0].set_title("Translation-like components")

    axes[1].scatter(point["W1"], point["rho"], s=9, alpha=0.35,
                    color=vs.SERIES[1], edgecolors="none", rasterized=True)
    axes[1].set_xlabel("$W_1$ (years)")
    axes[1].set_ylabel(r"$\rho$ of the Q-Q plot")
    axes[1].set_title("Shape agreement against distance")

    vs.suptitle(fig, "Squaring the age difference moves weight into the tails, so "
                 "the two\ndecompositions rank the same pair differently")
    fig.tight_layout()
    vs.savefig(fig, path)


def plot_quantile_difference(ages, lx_a, lx_b, label_a: str, label_b: str,
                             path: Path) -> None:
    """The quantile-difference function both decompositions work from."""
    dx_a = lt.dx_from_lx(np.asarray(lx_a, dtype=float))
    dx_b = lt.dx_from_lx(np.asarray(lx_b, dtype=float))
    levels = (np.arange(1, 1001) - 0.5) / 1000
    q_a = lt.quantiles_at(dx_a, ages, levels)
    q_b = lt.quantiles_at(dx_b, ages, levels)
    delta = q_a - q_b

    w1 = lt.w1_shift_dispersion(dx_a, dx_b, ages)
    w2 = lt.w2_squared_decomposition(dx_a, dx_b, ages)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))

    axes[0].plot(q_b, q_a, color=vs.SERIES[0], linewidth=2)
    lo = float(min(q_a.min(), q_b.min()))
    hi = float(max(q_a.max(), q_b.max()))
    axes[0].plot([lo, hi], [lo, hi], color=vs.INK_MUTED, linewidth=1.2,
                 linestyle=(0, (4, 3)))
    axes[0].set_xlabel(f"quantiles of {label_b}")
    axes[0].set_ylabel(f"quantiles of {label_a}")
    axes[0].set_title("Q-Q plot")
    vs.annotate(axes[0], rf"$\rho$ = {w2['rho_qq']:.4f}")

    axes[1].axhline(0, color=vs.BASELINE, linewidth=1.2)
    axes[1].plot(levels, delta, color=vs.INK_PRIMARY, linewidth=2)
    axes[1].fill_between(levels, delta, 0, where=delta > 0,
                         color=vs.DIVERGING_HIGH, alpha=0.25, linewidth=0)
    axes[1].fill_between(levels, delta, 0, where=delta < 0,
                         color=vs.DIVERGING_LOW, alpha=0.25, linewidth=0)
    axes[1].set_xlabel("quantile level $p$")
    axes[1].set_ylabel(r"$\delta(p) = Q_A(p) - Q_B(p)$  (years)")
    axes[1].set_title("Quantile difference")
    vs.annotate(
        axes[1],
        f"$W_1$ = {w1['W1_quantile']:.2f}\n"
        f"  shift {w1['shift_share']:.0%}, dispersion {w1['dispersion_share']:.0%}\n"
        f"$W_2^2$ = {w2['W2_squared']:.1f}\n"
        f"  location {w2['location_share']:.0%}, size {w2['size_share']:.0%}, "
        f"shape {w2['shape_share']:.0%}",
        loc="upper right",
    )

    vs.suptitle(fig, f"{label_a} versus {label_b}")
    fig.tight_layout()
    vs.savefig(fig, path)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def parse_period(text: str) -> tuple[int, int]:
    parts = text.replace("–", "-").split("-")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"expected FROM-TO, got {text!r}")
    return int(parts[0]), int(parts[1])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--periods", nargs="+", type=parse_period,
                        default=[parse_period(p) for p in DEFAULT_PERIODS],
                        metavar="FROM-TO",
                        help="periods for the within-country comparison")
    parser.add_argument("--years", nargs="+", type=int, default=DEFAULT_YEARS,
                        help="years for the between-country comparison")
    parser.add_argument("--sex-years", nargs="+", type=int,
                        default=DEFAULT_SEX_YEARS,
                        help="years for the women-versus-men comparison")
    parser.add_argument("--levels", type=int, default=1000,
                        help="quantile levels for the W2 decomposition "
                             "(waddR uses 1000)")
    parser.add_argument("--include-all-populations", action="store_true",
                        help="keep the overlapping HMD populations "
                             f"({', '.join(REDUNDANT_POPULATIONS)})")
    parser.add_argument("--quick", action="store_true",
                        help="one period and one year, for a fast check")
    args = parser.parse_args(argv)

    if args.quick:
        args.periods = [(2000, 2019)]
        args.years = [2000]
        args.sex_years = [2000]

    vs.apply_style()
    RESULTS.mkdir(parents=True, exist_ok=True)

    print("Loading period life tables ...")
    tables = load_period_lifetables()
    if not args.include_all_populations:
        tables = tables[~tables["Country"].isin(REDUNDANT_POPULATIONS)]
    wanted = sorted({y for period in args.periods for y in period}
                    | set(args.years) | set(args.sex_years))
    # "Both sexes" would add a third, largely redundant series to every panel.
    tables = tables[tables["Year"].isin(wanted)
                    & tables["Sex"].isin(["Women", "Men"])]
    if tables.empty:
        print("No life tables for the requested years.")
        return 1
    index, ages, lx = lt.survivorship_matrix(tables)
    print(f"  {len(index):,} life tables, "
          f"{index.get_level_values('Country').nunique()} populations, "
          f"years {sorted(set(index.get_level_values('Year')))}")

    print("\n[1] Within a country, across a period")
    within = within_country(index, ages, lx, args.periods, args.levels)
    within.to_csv(RESULTS / "decomposition_within_country.csv", index=False)
    print(f"  {len(within):,} comparisons -> "
          f"results/decomposition_within_country.csv")

    print("\n[2] Between countries, same year")
    between = between_countries(index, ages, lx, args.years, args.levels)
    between.to_csv(RESULTS / "decomposition_between_countries.csv", index=False)
    print(f"  {len(between):,} comparisons -> "
          f"results/decomposition_between_countries.csv")

    print("\n[3] Women against men")
    sexes = sex_gap(index, ages, lx, args.sex_years, args.levels)
    sexes.to_csv(RESULTS / "decomposition_sex_gap.csv", index=False)
    print(f"  {len(sexes):,} comparisons -> results/decomposition_sex_gap.csv")

    frames = {
        "within country over time": within,
        "between countries": between,
        "women vs men": sexes,
    }

    print("\n[4] Mean contributions")
    summary = pd.concat([
        share_summary(within, ["Period", "Sex"]).assign(
            comparison="within country over time"),
        share_summary(between, ["Year", "Sex"]).assign(
            comparison="between countries"),
        share_summary(sexes, ["Year"]).assign(comparison="women vs men"),
    ], ignore_index=True)
    lead = ["comparison", "Period", "Year", "Sex"]
    summary = summary[[c for c in lead if c in summary.columns]
                      + [c for c in summary.columns if c not in lead]]
    summary.to_csv(RESULTS / "decomposition_summary.csv", index=False)
    print("  -> results/decomposition_summary.csv")

    show = ["comparison", "Period", "Year", "Sex", "n_pairs", "mean_W1",
            "share_shift_pct", "share_dispersion_pct", "mean_W2_squared",
            "share_location_pct", "share_size_pct", "share_shape_pct"]
    print()
    print(summary[[c for c in show if c in summary.columns]]
          .to_string(index=False, float_format=lambda v: f"{v:,.1f}"))

    print("\n[5] Checking both decompositions reproduce their distance")
    checks = identity_check(frames)
    checks.to_csv(RESULTS / "decomposition_identity_check.csv", index=False)
    print(checks.to_string(index=False, float_format=lambda v: f"{v:,.3g}"))
    print("  -> results/decomposition_identity_check.csv")

    print("\n[6] Figures")
    period_order = [f"{a}-{b}" for a, b in args.periods]
    if not within.empty:
        plot_both_decompositions(
            within, "Period", PLOTS / "decomposition_within_country.png",
            "What mortality improvement is made of, by period",
            order=period_order)
    if not between.empty:
        plot_both_decompositions(
            between, "Year", PLOTS / "decomposition_between_countries.png",
            "What the gap between countries is made of, by year",
            order=sorted(between["Year"].unique()))
        plot_metric_disagreement(
            between, PLOTS / "decomposition_metric_disagreement.png")
    if not sexes.empty:
        plot_both_decompositions(
            sexes, "Year", PLOTS / "decomposition_sex_gap.png",
            "What the female advantage is made of, by year",
            order=sorted(sexes["Year"].unique()), row_col="comparison")

    if not between.empty:
        # The pair where dispersion carries the most of W1 in absolute terms.
        worst = between.loc[between["dispersion"].idxmax()]
        row_a = index.get_loc((worst["Country_A"], worst["Sex"], worst["Year"]))
        row_b = index.get_loc((worst["Country_B"], worst["Sex"], worst["Year"]))
        plot_quantile_difference(
            ages, lx[row_a], lx[row_b],
            f"{worst['Country_A']} {worst['Year']} ({worst['Sex']})",
            f"{worst['Country_B']} {worst['Year']} ({worst['Sex']})",
            PLOTS / "decomposition_quantile_example.png")

    print("\nDone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
