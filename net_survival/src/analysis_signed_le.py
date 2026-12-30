"""The Wasserstein distance as a sign-weighted life expectancy gap: empirics.

Applies Results 2 to 4 of the manuscript (see :mod:`signed_le`) to the HMD
period life tables and, if present, to the cause-of-death data of the
two-dimensional analysis.

What it produces
----------------
1.  **Age decomposition of every pair** (cross-country, sex gap, time trend --
    the same pairs as ``analysis_1d_period.py``).  For each pair, with A the
    longer-lived population: the exact contributions of age bands to ``W1``,
    to the life expectancy gap, and to their difference ``2 min(P, N)``, and the
    (signed) life disparity of both populations.
        -> results/signed_<comparison>.csv, results/signed_summary.csv,
           results/signed_crossing_by_age.csv
2.  **The examples of the manuscript** (Figure 1 and Table 3): the same
    decomposition by age band and by single year of age, with (remaining) and
    sign-weighted (remaining) life expectancy, (signed) life disparity, and the
    outsurvival statistic.
        -> results/signed_examples.csv, results/signed_examples_by_age.csv
3.  **Causes of death** (France against the United States, 2015-2019, if the
    Human Cause-of-Death Database files are in ``data/``): contributions of age
    and cause to ``W1`` and to the life expectancy gap on the abridged grid of
    ``analysis_2d.py``.  The total reproduces that script's ``W1``.
        -> results/signed_causes.csv

Every decomposition is checked against the directly computed ``W1`` and gap;
the largest residual is printed and stored.

Run::

    python src/analysis_signed_le.py
    python src/analysis_signed_le.py --quick          # short window
    python src/analysis_signed_le.py --skip causes
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import lifetable as lt
import signed_le as sl
from analysis_1d_period import TERMINAL_A, cross_year_pairs
from hmd_download import load_period_lifetables

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

# Age bands for reporting contributions.  An interval [x, x+1) is assigned by
# its starting age.
BANDS = [(0, 1), (1, 15), (15, 40), (40, 60), (60, 80), (80, 200)]
BAND_LABELS = ["0", "1-14", "15-39", "40-59", "60-79", "80+"]

# The pairs quoted in the manuscript: Figure 1 and Table 3.
EXAMPLES = [
    ("Japan vs USA, women 2019", ("JPN", "Women", 2019), ("USA", "Women", 2019)),
    ("England & Wales vs Iceland, 1849", ("GBRCENW", "Both", 1849), ("ISL", "Both", 1849)),
    ("Australia vs Latvia, men 2019", ("AUS", "Men", 2019), ("LVA", "Men", 2019)),
    ("USA vs Czechia, men 2019", ("USA", "Men", 2019), ("CZE", "Men", 2019)),
    ("Spain vs Korea, men 2019", ("ESP", "Men", 2019), ("KOR", "Men", 2019)),
]

BATCH = 4000
RESIDUAL_TOL = 1e-6
Q_MAX = 1.0 - 1e-12


# --------------------------------------------------------------------------
# Pairwise decomposition in batches
# --------------------------------------------------------------------------

def decompose_pairs(index: pd.MultiIndex, ages: np.ndarray, lx: np.ndarray,
                    pairs: list[tuple[int, int]], c: np.ndarray,
                    nodes: int) -> pd.DataFrame:
    """One row per pair with the band contributions."""
    names = list(index.names)
    keys = list(index)
    starts = ages[:-1]
    frames = []
    for first in range(0, len(pairs), BATCH):
        chunk = np.asarray(pairs[first:first + BATCH])
        la, lb = lx[chunk[:, 0]], lx[chunk[:, 1]]
        # A is the longer-lived member of the pair, as in the rest of the repo.
        swap = (lb @ c) > (la @ c)
        la, lb = np.where(swap[:, None], lb, la), np.where(swap[:, None], la, lb)
        rows_a = np.where(swap, chunk[:, 1], chunk[:, 0])
        rows_b = np.where(swap, chunk[:, 0], chunk[:, 1])

        dec = sl.decompose(la, lb, c, nodes=nodes)
        cw = sl.band_sums(dec["CW"][:, 0, :], starts, BANDS)
        ce = sl.band_sums(dec["Ce"][:, 0, :], starts, BANDS)

        out = {}
        for k, name in enumerate(names):
            out[f"{name}_A"] = [keys[r][k] for r in rows_a]
            out[f"{name}_B"] = [keys[r][k] for r in rows_b]
        out["e0_A"] = la @ c
        out["e0_B"] = lb @ c
        out["gap"] = dec["gap"]
        out["W1"] = dec["W1"]
        out["two_min_PN"] = dec["W1"] - np.abs(dec["gap"])
        out["reversal_share"] = np.where(dec["W1"] > 0,
                                         out["two_min_PN"] / np.where(dec["W1"] > 0, dec["W1"], 1), 0.0)
        for who, l in (("A", la), ("B", lb)):
            out[f"edag_{who}"] = sl.life_disparity(l, c)
            out[f"edag_sigma_{who}"] = sl.life_disparity(l, c, dec["sigma"])
        out["W1_residual"] = dec["W1_residual"]
        out["gap_residual"] = dec["gap_residual"]
        for b, label in enumerate(BAND_LABELS):
            out[f"Ce_{label}"] = ce[:, b]
            out[f"CW_{label}"] = cw[:, b]
            out[f"cross_{label}"] = cw[:, b] - ce[:, b]
        frames.append(pd.DataFrame(out))
        print(f"    {min(first + BATCH, len(pairs)):,} of {len(pairs):,} pairs")
    return lt.tidy_pair_frame(pd.concat(frames, ignore_index=True)) if frames else pd.DataFrame()


def summarise(frames: dict[str, pd.DataFrame], material: float = 0.05) -> pd.DataFrame:
    """One row per comparison: totals, residuals, and where crossings sit."""
    rows = []
    for name, df in frames.items():
        if df.empty:
            continue
        crossing = df[df["reversal_share"] > material]
        cross_total = crossing["two_min_PN"].sum()
        row = {
            "comparison": name,
            "n_pairs": len(df),
            "n_material_crossing": len(crossing),
            "mean_gap": df["gap"].mean(),
            "mean_W1": df["W1"].mean(),
            "mean_2min_PN": df["two_min_PN"].mean(),
            # skipna=False: a NaN residual is a failure, not a missing value.
            "max_abs_W1_residual": df["W1_residual"].abs().max(skipna=False),
            "max_abs_gap_residual": df["gap_residual"].abs().max(skipna=False),
        }
        # A common small mortality decline (Result 4b); A is the longer-lived one.
        narrows = df["edag_A"] < df["edag_B"]
        closer = df["edag_sigma_A"] < df["edag_sigma_B"]
        row["pct_decline_narrows_gap"] = 100.0 * narrows.mean()
        row["pct_decline_reduces_W1"] = 100.0 * closer.mean()
        row["pct_opposite_directions"] = 100.0 * (narrows != closer).mean()
        # Share of the cancelled part 2 min(P,N) located in each age band,
        # pooled over the pairs with a material crossing.
        for label in BAND_LABELS:
            row[f"share_cross_{label}_pct"] = (
                100.0 * crossing[f"cross_{label}"].sum() / cross_total
                if cross_total > 0 else np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def crossing_by_age(frames: dict[str, pd.DataFrame], material: float = 0.05
                    ) -> pd.DataFrame:
    """Mean band contributions, long format, for pairs with a material crossing."""
    rows = []
    for name, df in frames.items():
        sub = df[df["reversal_share"] > material]
        for label in BAND_LABELS:
            for kind, prefix in [("gap", "Ce"), ("W1", "CW"), ("2min(P,N)", "cross")]:
                rows.append({"comparison": name, "age_band": label,
                             "quantity": kind, "n_pairs": len(sub),
                             "mean_contribution": sub[f"{prefix}_{label}"].mean()
                             if len(sub) else np.nan})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# The examples of the manuscript
# --------------------------------------------------------------------------

def examples(tables: pd.DataFrame, max_age: int | None, terminal: float | None,
             nodes: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    keys = {k for _, a, b in EXAMPLES for k in (a, b)}
    wanted = tables.set_index(["Country", "Sex", "Year"]).index.isin(list(keys))
    sub = tables[wanted]
    if sub.empty:
        return pd.DataFrame(), pd.DataFrame()
    index, ages, lx = lt.survivorship_matrix(sub, max_age=max_age)
    c = lt.age_weights(ages, "lifetable", terminal=terminal)

    bands, by_age = [], []
    for label, ka, kb in EXAMPLES:
        if ka not in index or kb not in index:
            print(f"  {label}: not in the data, skipped")
            continue
        la, lb = lx[index.get_loc(ka)], lx[index.get_loc(kb)]
        if lb @ c > la @ c:
            ka, kb, la, lb = kb, ka, lb, la
        dec = sl.decompose(la, lb, c, nodes=nodes)
        cw, ce = dec["CW"][0], dec["Ce"][0]
        row = {"example": label, "A": "/".join(map(str, ka)),
               "B": "/".join(map(str, kb)), "gap": dec["gap"], "W1": dec["W1"],
               "two_min_PN": dec["W1"] - abs(dec["gap"]),
               "W1_residual": dec["W1_residual"],
               # Chance that the shorter-lived population's individual lives longer.
               "outsurvival": lt.outsurvival(lb, la)}
        sigma = dec["sigma"]
        for who, l in (("A", la), ("B", lb)):
            row[f"e0_{who}"] = l @ c
            row[f"e_sigma_{who}"] = sl.signed_life_expectancy(l, c, sigma)
            row[f"edag_{who}"] = sl.life_disparity(l, c)
            row[f"edag_sigma_{who}"] = sl.life_disparity(l, c, sigma)
            # Person-years lived before the first crossing.  Under the trapezoid
            # rule the sign changes halfway between two ages: if sigma first
            # differs at age 71, this is the temporary life expectancy up to 70.5.
            first = np.cumprod(sigma == sigma[0]).astype(bool)
            row[f"temporary_e0_{who}"] = c[first] @ l[first]
        cwb = sl.band_sums(cw, ages[:-1], BANDS)
        ceb = sl.band_sums(ce, ages[:-1], BANDS)
        for b, band in enumerate(BAND_LABELS):
            row[f"Ce_{band}"] = ceb[b]
            row[f"CW_{band}"] = cwb[b]
            row[f"cross_{band}"] = cwb[b] - ceb[b]
        bands.append(row)

        by_age.append(pd.DataFrame({
            "example": label, "age": ages[:-1],
            "Ce": ce, "CW": cw, "cross": cw - ce,
            "e_A": sl.remaining_life_expectancy(la, ages, c)[:-1],
            "e_B": sl.remaining_life_expectancy(lb, ages, c)[:-1],
            "etilde_A": sl.remaining_life_expectancy(la, ages, c, sigma)[:-1],
            "etilde_B": sl.remaining_life_expectancy(lb, ages, c, sigma)[:-1],
            "sigma": sigma[:-1],
        }))
    return (pd.DataFrame(bands),
            pd.concat(by_age, ignore_index=True) if by_age else pd.DataFrame())


# --------------------------------------------------------------------------
# Causes of death
# --------------------------------------------------------------------------

def causes(years: tuple[int, int], nodes: int) -> pd.DataFrame:
    """Age-by-cause decomposition of W1 on the abridged grid of analysis_2d."""
    import analysis_2d as a2
    from hmd_download import check_cause_of_death_data

    if not check_cause_of_death_data():
        return pd.DataFrame()
    deaths, exposures = a2.load_cause_data(years)
    rates = a2.death_rates(deaths, exposures)
    long = a2.to_long(rates, "death_rate", [f"m{c[1:]}" for c in a2.DEATH_COLS],
                      a2.AGE_GROUPS)

    ages = a2.MIDPOINTS
    c = lt.age_weights(ages, "grid")
    starts = np.array([a2.age_start(a) for a in a2.AGE_ORDER], dtype=float)
    n = np.diff(starts, append=starts[-1] + 5.0)
    ax = n / 2.0

    def population(group: pd.DataFrame):
        wide = (group.pivot_table(index="age", columns="cause",
                                  values="death_rate", aggfunc="sum")
                     .reindex(index=a2.AGE_ORDER, columns=a2.CAUSE_ORDER,
                              fill_value=0.0))
        m_cause = wide.to_numpy(dtype=float)
        m = m_cause.sum(axis=1)
        # Exactly the abridged life table of analysis_2d.multi_decrement_life_table.
        q = np.clip((n * m) / (1.0 + (n - ax) * m), 0.0, 1.0)
        q[-1] = 1.0
        # A group with q = 1 before the open interval (extreme rates in small
        # cells) would make the hazard infinite.  Capping it at Q_MAX leaves
        # l(x) below 1e-12 afterwards, which changes W1 by less than 1e-10.
        h = -np.log1p(-np.minimum(q[:-1], Q_MAX))
        lx = sl.lx_from_hazard(h)
        with np.errstate(invalid="ignore", divide="ignore"):
            share = np.where(m[:, None] > 0, m_cause / m[:, None], 0.0)[:-1]
        return lx, (h[:, None] * share).T              # (K, n-1)

    rows = []
    for (year, sex), group in long.groupby(["year", "sex"]):
        countries = sorted(group["country"].unique())
        pops = {k: population(group[group["country"] == k]) for k in countries}
        for i, ka in enumerate(countries):
            for kb in countries[i + 1:]:
                (la, ha), (lb, hb) = pops[ka], pops[kb]
                a, b = ka, kb
                if lb @ c > la @ c:
                    a, b, la, lb, ha, hb = kb, ka, lb, la, hb, ha
                dec = sl.decompose(la, lb, c, ha, hb, nodes=nodes)
                for k, cause in enumerate(a2.CAUSE_ORDER):
                    for j, label in enumerate(a2.AGE_ORDER[:-1]):
                        rows.append({
                            "country_A": a, "country_B": b, "year": int(year),
                            "sex": a2.SEX_NAMES.get(sex, str(sex)),
                            "cause": cause, "age_group": label,
                            "CW": dec["CW"][k, j], "Ce": dec["Ce"][k, j],
                            "cross": dec["CW"][k, j] - dec["Ce"][k, j],
                            "W1_pair": dec["W1"], "gap_pair": dec["gap"],
                            "W1_residual": dec["W1_residual"],
                        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--years", nargs=2, type=int, default=(1990, 2020),
                        metavar=("FROM", "TO"))
    parser.add_argument("--trend-years", nargs=2, type=int, default=(1990, 2019),
                        metavar=("FROM", "TO"))
    parser.add_argument("--cause-years", nargs=2, type=int, default=(2015, 2019),
                        metavar=("FROM", "TO"))
    parser.add_argument("--max-age", type=int, default=None,
                        help="close the age range with an open-ended group, as "
                             "in analysis_1d_period.py")
    parser.add_argument("--nodes", type=int, default=sl.GL_NODES,
                        help="Gauss-Legendre nodes for the line integral")
    parser.add_argument("--skip", nargs="+", default=[],
                        choices=["pairs", "examples", "causes"])
    parser.add_argument("--quick", action="store_true",
                        help="short window, for a fast check")
    args = parser.parse_args(argv)
    if args.quick:
        args.years, args.trend_years = (2010, 2014), (2010, 2014)

    RESULTS.mkdir(parents=True, exist_ok=True)
    terminal = None if args.max_age is None else TERMINAL_A
    worst = []

    print("Loading period life tables ...")
    tables = load_period_lifetables()

    if "pairs" not in args.skip:
        year_from, year_to = args.years
        window = tables[tables["Year"].between(year_from, year_to)
                        & tables["Sex"].isin(["Women", "Men"])]
        index, ages, lx = lt.survivorship_matrix(window, max_age=args.max_age)
        c = lt.age_weights(ages, "lifetable", terminal=terminal)
        print(f"  {len(index):,} life tables, {year_from}-{year_to}")

        sets = {
            "cross-country": lt.pairs_within_group(index),
            "sex gap": lt.pairs_within_group(index, group_levels=("Country", "Year"),
                                             vary_level="Sex"),
            "time trend": cross_year_pairs(index, *args.trend_years),
        }
        frames = {}
        for name, pairs in sets.items():
            print(f"\n[1] {name}: {len(pairs):,} pairs")
            frames[name] = decompose_pairs(index, ages, lx, pairs, c, args.nodes)
            stem = "signed_" + name.replace(" ", "_").replace("-", "_")
            frames[name].to_csv(RESULTS / f"{stem}.csv", index=False)
            print(f"  -> results/{stem}.csv")
        trend = frames["time trend"]
        if not trend.empty:
            frames["time trend (same population)"] = trend[
                trend["Country_A"] == trend["Country_B"]]

        summary = summarise(frames)
        summary.to_csv(RESULTS / "signed_summary.csv", index=False)
        crossing_by_age(frames).to_csv(RESULTS / "signed_crossing_by_age.csv",
                                       index=False)
        print("\n[2] Summary")
        show = ["comparison", "n_pairs", "mean_gap", "mean_W1", "mean_2min_PN",
                "max_abs_W1_residual"]
        print(summary[show].to_string(index=False, float_format=lambda v: f"{v:,.4g}"))
        print("\n  Where the cancelled part 2min(P,N) sits (pairs with Lambda > 0.05, %):")
        cols = ["comparison"] + [f"share_cross_{b}_pct" for b in BAND_LABELS]
        print(summary[cols].to_string(index=False, float_format=lambda v: f"{v:,.1f}"))
        print("  -> results/signed_summary.csv, results/signed_crossing_by_age.csv")
        worst += [summary["max_abs_W1_residual"].max(),
                  summary["max_abs_gap_residual"].max()]

    if "examples" not in args.skip:
        print("\n[3] The examples of Figure 1 and Table 3")
        bands, by_age = examples(tables, args.max_age, terminal, args.nodes)
        if not bands.empty:
            bands.to_csv(RESULTS / "signed_examples.csv", index=False)
            by_age.to_csv(RESULTS / "signed_examples_by_age.csv", index=False)
            show = ["example", "gap", "W1", "two_min_PN"] + \
                   [f"cross_{b}" for b in BAND_LABELS]
            print(bands[show].to_string(index=False, float_format=lambda v: f"{v:,.3f}"))
            print("  -> results/signed_examples.csv, results/signed_examples_by_age.csv")
            worst.append(bands["W1_residual"].abs().max(skipna=False))

    if "causes" not in args.skip:
        print("\n[4] Causes of death")
        try:
            by_cause = causes(tuple(args.cause_years), args.nodes)
        except ImportError as exc:
            print(f"  skipped: {exc}")
            by_cause = pd.DataFrame()
        if not by_cause.empty:
            by_cause.to_csv(RESULTS / "signed_causes.csv", index=False)
            totals = (by_cause.groupby(["sex", "year", "cause"])[["Ce", "CW", "cross"]]
                              .sum()
                              .groupby(["sex", "cause"]).mean())
            print("  Mean contribution per year, by cause (years):")
            print(totals.to_string(float_format=lambda v: f"{v:,.3f}"))
            print("  -> results/signed_causes.csv")
            worst.append(by_cause["W1_residual"].abs().max(skipna=False))

    if worst:
        largest = float(np.max(worst))          # NaN if any residual is NaN
        print(f"\n[5] Largest residual of any decomposition: {largest:.2e}")
        if not largest <= RESIDUAL_TOL:
            print(f"  WARNING: above {RESIDUAL_TOL:g} or undefined; check the "
                  f"input for zero or missing rates, or increase --nodes")
            return 1
    print("\nDone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
