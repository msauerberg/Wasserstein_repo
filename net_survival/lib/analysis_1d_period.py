"""One-dimensional Wasserstein analysis on HMD *period* life tables.

Compares all-cause age-at-death distributions between populations and asks how
far the Wasserstein-1 distance departs from the life-expectancy gap.  The two
coincide exactly when the survivorship functions do not cross, so most of this
script is about crossovers.

Three comparisons
-----------------
1.  **Cross-country.**  Every pair of populations within the same calendar year
    and sex, 1990-2020.
2.  **Sex gap.**  Women against men within the same population and year,
    1990-2020.
3.  **Time trend.**  Every combination of a population in 1990 with a
    population in 2019, by sex.  The same-population subset of those pairs is
    the pure within-population time trend and is reported separately.

For every comparison the script reports the crossover indicator

    Z(x) = H_A(x) - H_B(x) = -ln(l_A(x) / l_B(x)),

the ages at which it changes sign, and the decomposition

    W1 = (e0_A - e0_B) + 2 * min(P, N),

where P and N are the positive and negative parts of l_A - l_B, i.e. the areas
over the ages where Z(x) < 0 and Z(x) > 0.  Everything is computed twice: as it
stands, and assuming no mortality below age 30, so that all deaths fall at ages
30 and above.

Three populations
-----------------
The cross-country comparison is additionally run under three frameworks, on the
same pairs:

*life table*
    deaths are l(x) * m(x); the curve is l(x) and its integral is e_0.
*population*
    deaths are the observed counts N(x) * m(x); the curve is the complementary
    CDF of that distribution and its first moment is the observed mean age at
    death.
*constant birth*
    the curve is the complementary CDF of S(x,t) * m(x,t), where
    S(x,t) = prod_{a<x} p(a, t-x+a) are the survivors of a population fed a
    constant stream of births and closed to migration.  Its first moment is the
    standardized mean age at death; the integral of S itself is the
    cross-sectional average length of life (CAL), reported alongside.  Needs a
    century-long uninterrupted series, so it covers far fewer populations.

Every HMD population code is used by default, including the nested ones
(Germany and its East/West parts, the United Kingdom and its constituent
countries, and so on).  Pass ``--exclude-overlapping`` to drop them; note that
near-identical survivorship curves cross readily, so keeping them raises the
crossing frequencies.

Run::

    python src/analysis_1d_period.py
    python src/analysis_1d_period.py --years 1990 2020 --trend-years 1990 2019
    python src/analysis_1d_period.py --quick        # small, fast run

The appendix sensitivity analysis closes the age range at 100+ instead::

    python src/analysis_1d_period.py --max-age 100 --out-dir max_age_100
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

import crossover_plots as cp
import lifetable as lt
import vizstyle as vs
from hmd_download import (
    REDUNDANT_POPULATIONS,
    load_deaths,
    load_exposures,
    load_period_lifetables,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PLOTS = ROOT / "plots"

START_AGES = (0, 30)
SUFFIXES = ("", "_30")

# The full age range the database reaches, 0..110, is the default.  There
# l(110) is negligible -- 3e-5 on average -- so the last interval needs no
# special weight and e_0 is a plain sum of l(x); that keeps the arithmetic of
# the W1 identity as simple as it can be.
#
# ``--max-age 100`` reruns everything on 0..99,100+ instead, which is the
# sensitivity analysis reported in the appendix.  Then the open interval does
# carry weight, and it is closed as L(100+) = a * l(100) following
# Preston et al. (2001), with a = 1/m(100+) from the deaths at ages 100 and
# above over the matching exposure.  A single fixed a is used for every
# population: the weight has to be common to both members of a pair for the
# identity to hold, and per-population estimates are badly behaved anyway --
# in the smallest populations they rest on one or two deaths and reach 9 years
# of remaining life at age 100.  Because l(100) averages 0.012, the fixed value
# costs 0.004 years of e_0 on average.
MAX_AGE: int | None = None
TERMINAL_A = 2.0


def _fmt(value) -> str:
    return f"{value:,.2f}" if isinstance(value, (int, float, np.floating)) else str(value)


# --------------------------------------------------------------------------
# Pair construction
# --------------------------------------------------------------------------

def cross_year_pairs(index: pd.MultiIndex, year_a: int, year_b: int,
                     within: Sequence[str] = ("Sex",)) -> list[tuple[int, int]]:
    """Every combination of a series in ``year_a`` with one in ``year_b``.

    Pairs are formed across all populations, so the result contains both
    same-population comparisons (the pure time trend) and different-population
    ones.  Only the ``within`` levels -- by default the sex -- have to agree.
    """
    names = list(index.names)
    year_pos = names.index("Year")
    keep = [names.index(level) for level in within]

    buckets_a: dict[tuple, list[int]] = {}
    buckets_b: dict[tuple, list[int]] = {}
    for row, key in enumerate(index):
        stratum = tuple(key[p] for p in keep)
        if key[year_pos] == year_a:
            buckets_a.setdefault(stratum, []).append(row)
        elif key[year_pos] == year_b:
            buckets_b.setdefault(stratum, []).append(row)

    pairs: list[tuple[int, int]] = []
    for stratum, rows_a in buckets_a.items():
        for ia in rows_a:
            pairs.extend((ia, ib) for ib in buckets_b.get(stratum, []))
    return pairs


def observed_deaths(source: str, countries, year_from: int, year_to: int
                    ) -> pd.DataFrame:
    """Observed deaths by age, ``N(x) * m(x)``, in ``Country/Sex/Year/Age`` form.

    HMD defines the death rate as ``m(x) = D(x) / E(x)`` with ``E`` the
    person-years of exposure, so ``N(x) * m(x)`` with ``N = E`` is just the
    registered death count.  Two ways of getting there are offered because they
    are not quite the same number:

    ``"deaths"`` (default)
        ``Deaths_1x1`` as published -- the actual registered deaths, i.e.
        ``N(x) * m(x)`` with the *raw* observed rate.
    ``"exposures-x-mx"``
        ``Exposures_1x1`` multiplied by the ``mx`` column of the period life
        table, forming the product explicitly.  This is *not* identical: the
        life-table ``mx`` is model-smoothed above roughly age 80 rather than
        being the raw ``D/E``, so the two diverge in the oldest ages and the
        resulting mean age at death differs by a few hundredths of a year.  The
        default is preferred precisely because it carries no smoothing.

    ``Population.txt`` is deliberately not used: it is the January 1st head
    count, whereas ``m(x)`` is defined against person-years of exposure, so
    ``Population * m`` would mismatch numerator and denominator.
    """
    if source == "deaths":
        deaths = load_deaths()
    elif source == "exposures-x-mx":
        exposures = load_exposures()
        rates = load_period_lifetables(drop_incomplete=False)[
            ["Country", "Sex", "Year", "Age", "mx"]
        ]
        deaths = exposures.merge(rates, on=["Country", "Sex", "Year", "Age"])
        deaths["Deaths"] = deaths["Exposure"] * deaths["mx"]
        deaths = deaths.drop(columns=["Exposure", "mx"])
    else:
        raise ValueError(f"unknown population source {source!r}")

    return deaths[
        deaths["Country"].isin(set(countries))
        & deaths["Year"].between(year_from, year_to)
        & deaths["Sex"].isin(["Women", "Men"])
    ]


def open_interval_a(max_age: int, countries, year_from: int, year_to: int
                    ) -> pd.Series:
    """``a(omega+) = 1/m(omega+)`` per population, from aggregated counts.

    The rate for the open-ended age group is the deaths at ages ``max_age`` and
    above divided by the matching exposure, both summed over those ages, and the
    survivors of that group live on average ``1/m`` further years.  That is what
    closes the life table: ``L(omega+) = l(omega)/m(omega+)``
    (Preston et al. 2001).

    Reported for reference and used to justify ``TERMINAL_A``; the analyses pass
    the fixed value, not this series.
    """
    deaths = load_deaths()
    exposures = load_exposures()
    sel = lambda df: df[
        df["Country"].isin(set(countries))
        & df["Year"].between(year_from, year_to)
        & df["Sex"].isin(["Women", "Men"])
        & (df["Age"] >= max_age)
    ]
    key = ["Country", "Sex", "Year"]
    d = sel(deaths).groupby(key)["Deaths"].sum()
    e = sel(exposures).groupby(key)["Exposure"].sum()
    m = (d / e).replace([np.inf, -np.inf], np.nan).dropna()
    m = m[m > 0]
    return (1.0 / m).rename("terminal_a")


def report_open_interval_rate(max_age: int, countries, year_from: int,
                              year_to: int) -> None:
    """Print the empirical distribution of ``1/m(omega+)`` behind TERMINAL_A."""
    a = open_interval_a(max_age, countries, year_from, year_to)
    print(f"  a({max_age}+) = 1/m({max_age}+) over {len(a):,} populations: "
          f"mean {a.mean():.2f}, median {a.median():.2f}, "
          f"5th-95th {a.quantile(.05):.2f}-{a.quantile(.95):.2f}, "
          f"range {a.min():.2f}-{a.max():.2f}")
    print(f"  using the fixed value a = {TERMINAL_A} for every comparison")


def constant_birth_frameworks(lifetables: pd.DataFrame, year_from: int,
                              year_to: int, max_age: int,
                              terminal: float | None = None
                              ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pairwise results for the constant-birth (CAL) framework.

    Returns ``(on_S, on_Dstd)``.  The first compares the constant-birth survival
    curves ``S(x,t)`` themselves, whose integral is the cross-sectional average
    length of life.  The second compares the standardized age-at-death
    distributions ``S(x,t) m(x,t)``, whose mean is the standardized mean age at
    death; that one is the like-for-like member of the framework comparison,
    since it is a complementary CDF as the other two frameworks' curves are.
    """
    years = list(range(year_from, year_to + 1))
    sexes = lifetables[lifetables["Sex"].isin(["Women", "Men"])]

    s_index, ages, S = lt.cal_survival_matrix(sexes, years, max_age=max_age)
    if len(s_index) == 0:
        return pd.DataFrame(), pd.DataFrame()
    print(f"  {len(s_index):,} constant-birth curves on ages 0-{max_age}, "
          f"{s_index.get_level_values('Country').nunique()} populations")

    pairs = lt.pairs_within_group(s_index)
    print(f"  {len(pairs):,} pairs to compare")
    on_s = lt.tidy_pair_frame(
        lt.run_pairs(s_index, ages, S, pairs, start_ages=START_AGES,
                     terminal=terminal))

    d_index, d_ages, d_G = lt.standardized_death_matrix(sexes, s_index, S, ages)
    on_d = pd.DataFrame()
    if len(d_index):
        d_pairs = lt.pairs_within_group(d_index)
        on_d = lt.tidy_pair_frame(
            lt.run_pairs(d_index, d_ages, d_G, d_pairs, start_ages=START_AGES,
                         terminal=terminal))
    return on_s, on_d


FLOORS = (0.0, 1e-12, 1e-9, 1e-6, 1e-4)


def tail_floor_scan(curves: dict[str, tuple], pairs_by_curve: dict[str, list]
                    ) -> pd.DataFrame:
    """Crossing share by tail floor, to show what the floor is worth.

    ``Z(x) = -ln(l_A/l_B)`` is undefined once a curve reaches zero, which the
    observed-death curves of the population framework do as soon as the deaths
    are exhausted.  Floating point then undershoots to about ``-1e-16`` and an
    unfloored log-ratio manufactures sign changes in a part of the age range
    that carries no mass at all.  This scan quantifies the resulting bias.
    """
    rows = []
    for name, (index, ages, G) in curves.items():
        pairs = pairs_by_curve[name]
        for floor in FLOORS:
            crossed = 0
            for ia, ib in pairs:
                Z = lt.cumulative_hazard_difference(G[ia], G[ib], min_lx=floor)
                if lt.sign_change_ages(ages, Z):
                    crossed += 1
            rows.append({"framework": name, "floor": floor,
                         "n_pairs": len(pairs),
                         "pct": 100.0 * crossed / len(pairs)})
            print(f"    {name:11s} floor {floor:.0e}: {rows[-1]['pct']:.2f}%")
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Summaries
# --------------------------------------------------------------------------

def summarise(frames: dict[str, pd.DataFrame], key: str = "comparison"
              ) -> pd.DataFrame:
    """One row per frame and age range: crossing share, distance, and fit."""
    rows = []
    for name, frame in frames.items():
        if frame.empty:
            continue
        for suffix in SUFFIXES:
            gap, w1 = frame[f"ex_diff{suffix}"], frame[f"W1{suffix}"]
            penalty = 2 * frame[f"min_PN{suffix}"]
            n_cross = frame[f"n_crossings{suffix}"]
            rows.append({
                key: name,
                "start_age": 0 if suffix == "" else int(suffix.lstrip("_")),
                "n_pairs": len(frame),
                "pct_with_crossing": 100.0 * (n_cross > 0).mean(),
                "pct_multiple_crossings": 100.0 * (n_cross > 1).mean(),
                # A crossing counts as material when the runs outside the
                # leading one command at least 5 per cent of W1.  Counting bare
                # crossings overstates disagreement badly, because most of them
                # are weightless grazes in the tail.
                "pct_material_crossing":
                    100.0 * (frame[f"reversal_share{suffix}"] > 0.05).mean(),
                "mean_reversal_share":
                    frame[f"reversal_share{suffix}"].mean(),
                "mean_advantage_regimes":
                    frame[f"advantage_regimes{suffix}"].mean(),
                "mean_n_crossings": n_cross.mean(),
                "max_n_crossings": int(n_cross.max()),
                "median_first_crossing_age":
                    frame[f"first_crossing_age{suffix}"].median(),
                "mean_gap": gap.mean(),
                "max_gap": gap.max(),
                "mean_W1": w1.mean(),
                "max_W1": w1.max(),
                "mean_2min_PN": penalty.mean(),
                "max_2min_PN": penalty.max(),
                "mean_excess_share_pct":
                    100.0 * (penalty / w1.replace(0, np.nan)).mean(),
                "pearson_r": pearsonr(gap, w1)[0],
                "pct_gap_off_by_over_1y": 100.0 * ((w1 - gap) > 1.0).mean(),
                "max_abs_identity_residual":
                    frame[f"identity_residual{suffix}"].abs().max(),
            })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--years", nargs=2, type=int, default=(1990, 2020),
                        metavar=("FROM", "TO"),
                        help="window for the cross-country and sex-gap analyses")
    parser.add_argument("--trend-years", nargs=2, type=int, default=(1990, 2019),
                        metavar=("FROM", "TO"),
                        help="the two years compared in the time-trend analysis")
    parser.add_argument("--population-source", default="deaths",
                        choices=["deaths", "exposures-x-mx"],
                        help="how to obtain the observed deaths N(x)*m(x)")
    parser.add_argument("--cal-max-age", type=int, default=100,
                        help="highest age for the constant-birth curve S(x,t)")
    parser.add_argument("--max-age", type=int, default=MAX_AGE,
                        help="close the age range at this age with an open-ended "
                             "group; the default uses the full range to 110, "
                             "where no closeout weight is needed")
    parser.add_argument("--out-dir", default=None,
                        help="write the CSVs to this subdirectory of results/ "
                             "instead of results/ itself")
    parser.add_argument("--exclude-overlapping", action="store_true",
                        help="drop the nested HMD populations "
                             f"({', '.join(REDUNDANT_POPULATIONS)}); by default "
                             "every population code is used")
    parser.add_argument("--tail-floor-scan", action="store_true",
                        help="also recount crossings at several tail floors "
                             "(five times the work of the main count)")
    parser.add_argument("--quick", action="store_true",
                        help="short window, for a fast check")
    args = parser.parse_args(argv)

    if args.quick:
        args.years, args.trend_years = (2010, 2014), (2010, 2014)

    max_age = args.max_age
    # The closeout weight is only needed when the range is actually cut short.
    terminal = None if max_age is None else TERMINAL_A
    results = RESULTS if args.out_dir is None else RESULTS / args.out_dir
    out = results.name if args.out_dir else "results"

    vs.apply_style()
    results.mkdir(parents=True, exist_ok=True)
    year_from, year_to = args.years
    trend_a, trend_b = args.trend_years
    window = f"{year_from}-{year_to}"

    print("Loading period life tables ...")
    lifetables = load_period_lifetables()
    if args.exclude_overlapping:
        lifetables = lifetables[~lifetables["Country"].isin(REDUNDANT_POPULATIONS)]
    lifetables = lifetables[lifetables["Sex"].isin(["Women", "Men"])]
    print(f"  {len(lifetables):,} rows, {lifetables['Country'].nunique()} "
          f"populations, years {lifetables['Year'].min()}-"
          f"{lifetables['Year'].max()}")

    window_tables = lifetables[lifetables["Year"].between(year_from, year_to)]
    index, ages, lx = lt.survivorship_matrix(window_tables, max_age=max_age)
    print(f"  {len(index):,} life tables in {window} on ages "
          f"{ages.min()}-{ages.max()}+")

    if max_age is not None:
        report_open_interval_rate(max_age, set(window_tables["Country"]),
                                  year_from, year_to)
    else:
        print(f"  full age range, mean l({ages.max()}) = "
              f"{lx[:, -1].mean():.2e}; no closeout weight needed")

    # ---- 1. cross-country, within year and sex ---------------------------
    print(f"\n[1] Cross-country comparison, {window}, women and men")
    cc_pairs = lt.pairs_within_group(index)
    print(f"  {len(cc_pairs):,} pairs to compare")
    cross_country = lt.tidy_pair_frame(
        lt.run_pairs(index, ages, lx, cc_pairs, start_ages=START_AGES,
                     terminal=terminal))
    cross_country.to_csv(results / "period_cross_country.csv", index=False)
    print(f"  {len(cross_country):,} comparisons -> "
          f"{out}/period_cross_country.csv")

    # ---- 2. sex gap, within population and year --------------------------
    print(f"\n[2] Sex gap analysis, {window}")
    sex_pairs = lt.pairs_within_group(index, group_levels=("Country", "Year"),
                                      vary_level="Sex")
    sex_gap = lt.tidy_pair_frame(
        lt.run_pairs(index, ages, lx, sex_pairs, start_ages=START_AGES,
                     terminal=terminal))
    sex_gap.to_csv(results / "period_sex_gap.csv", index=False)
    print(f"  {len(sex_gap):,} comparisons -> {out}/period_sex_gap.csv")

    # ---- 3. time trend, trend_a against trend_b --------------------------
    print(f"\n[3] Time trend analysis, {trend_a} against {trend_b}")
    trend_pairs = cross_year_pairs(index, trend_a, trend_b)
    print(f"  {len(trend_pairs):,} pairs to compare")
    time_trend = lt.tidy_pair_frame(
        lt.run_pairs(index, ages, lx, trend_pairs, start_ages=START_AGES,
                     terminal=terminal))
    time_trend.to_csv(results / "period_time_trend.csv", index=False)
    print(f"  {len(time_trend):,} comparisons -> {out}/period_time_trend.csv")
    same = time_trend[time_trend["Country_A"] == time_trend["Country_B"]].copy()
    if not same.empty:
        same.to_csv(results / "period_time_trend_same_population.csv",
                    index=False)
        print(f"  of which same population: {len(same):,} -> "
              f"{out}/period_time_trend_same_population.csv")

    comparisons = {
        "cross-country": cross_country,
        "time trend": time_trend,
        "sex gap": sex_gap,
    }
    if not same.empty:
        comparisons["time trend (same population)"] = same

    # ---- 4. the population framework, N(x) * m(x) ------------------------
    print("\n[4] Cross-country pairs under the population framework N(x)*m(x)")
    print(f"  observed deaths from: {args.population_source}")
    deaths = observed_deaths(args.population_source,
                             set(window_tables["Country"]), year_from, year_to)
    d_index, d_ages, d_G = lt.observed_survival_matrix(deaths, max_age=max_age)
    keep = d_index.isin(d_index.intersection(index))
    d_index, d_G = d_index[keep], d_G[keep]
    d_pairs = lt.pairs_within_group(d_index)
    print(f"  {len(d_pairs):,} pairs to compare")
    popn = lt.tidy_pair_frame(
        lt.run_pairs(d_index, d_ages, d_G, d_pairs, start_ages=START_AGES,
                     terminal=terminal))
    popn.to_csv(results / "period_cross_country_population.csv", index=False)
    print(f"  {len(popn):,} comparisons -> "
          f"{out}/period_cross_country_population.csv")

    if args.tail_floor_scan:
        print("\n[4b] Sensitivity of the crossing share to the tail floor")
        floor_scan = tail_floor_scan(
            {"life table": (index, ages, lx),
             "population": (d_index, d_ages, d_G)},
            {"life table": cc_pairs, "population": d_pairs})
        floor_scan.to_csv(results / "period_tail_floor_sensitivity.csv",
                          index=False)
        print(f"  -> {out}/period_tail_floor_sensitivity.csv")

    # ---- 5. the constant-birth framework, S(x,t) -------------------------
    print("\n[5] Cross-country pairs under the constant-birth framework (CAL)")
    cal, cal_std = constant_birth_frameworks(lifetables, year_from, year_to,
                                             args.cal_max_age, terminal)
    if cal.empty:
        print("  skipped: no population has an uninterrupted "
              f"{args.cal_max_age}-year series ending in {window}")
    else:
        cal.to_csv(results / "period_constant_birth_S.csv", index=False)
        print(f"  {len(cal):,} comparisons on S(x,t) -> "
              f"{out}/period_constant_birth_S.csv")
        if not cal_std.empty:
            cal_std.to_csv(results / "period_constant_birth.csv", index=False)
            print(f"  {len(cal_std):,} comparisons on S(x,t)m(x,t) -> "
                  f"{out}/period_constant_birth.csv")

    frameworks = {"life table": cross_country, "population": popn}
    if not cal_std.empty:
        frameworks["constant birth"] = cal_std

    # ---- 6. summaries ----------------------------------------------------
    print("\n[6] The three comparisons")
    by_comparison = summarise(comparisons)
    by_comparison.insert(1, "window", window)
    by_comparison.to_csv(results / "period_comparison_summary.csv", index=False)
    show = ["comparison", "start_age", "n_pairs", "pct_with_crossing",
            "pct_multiple_crossings", "median_first_crossing_age", "mean_gap",
            "mean_W1", "mean_2min_PN", "mean_excess_share_pct", "pearson_r"]
    print(by_comparison[show].to_string(index=False, float_format=_fmt))
    print(f"  -> {out}/period_comparison_summary.csv")

    print("\n[7] The three frameworks (cross-country pairs)")
    by_framework = summarise(frameworks, key="framework")
    if not cal.empty:
        by_framework = pd.concat(
            [by_framework, summarise({"constant birth (S, CAL)": cal},
                                     key="framework")], ignore_index=True)
    by_framework.to_csv(results / "period_framework_summary.csv", index=False)
    print(by_framework[["framework", "start_age", "n_pairs",
                        "pct_with_crossing", "pct_multiple_crossings",
                        "median_first_crossing_age", "mean_gap", "mean_W1",
                        "mean_2min_PN", "pearson_r",
                        "pct_gap_off_by_over_1y"]]
          .to_string(index=False, float_format=_fmt))
    print(f"  -> {out}/period_framework_summary.csv")

    print("\n[8] Identity check: max |W1 - |gap| - 2 min(P,N)|")
    for label, frame in [("comparisons", by_comparison),
                         ("frameworks", by_framework)]:
        print(f"  {label}: {frame['max_abs_identity_residual'].max():.3g}")

    # ---- 9. figures ------------------------------------------------------
    print("\n[9] Figures")
    cp.plot_gap_vs_w1(cross_country, PLOTS / "period_e0gap_vs_W1.png",
                      f"Life-expectancy gap against $W_1$, cross-country "
                      f"{window}")
    cp.plot_w1_vs_mean_age(frameworks, PLOTS / "period_W1_vs_mean_age.png")
    cp.plot_crossing_share_by_year(frameworks,
                                   PLOTS / "period_crossing_share_by_year.png")
    cp.plot_first_crossing_age(frameworks, PLOTS / "period_first_crossing_age.png")
    cp.plot_n_crossings(frameworks, PLOTS / "period_n_crossings.png")
    cp.plot_advantage(frameworks, PLOTS / "period_advantage.png")
    cp.plot_excess_vs_gap(cross_country, PLOTS / "period_excess_vs_gap.png")
    cp.plot_kl_jaccard(cross_country, PLOTS / "period_kl_jaccard_vs_W1.png")

    worst = cross_country.loc[cross_country["min_PN"].idxmax()]
    row_a = index.get_loc((worst["Country_A"], worst["Sex"], worst["Year"]))
    row_b = index.get_loc((worst["Country_B"], worst["Sex"], worst["Year"]))
    cp.plot_crossover_example(
        ages, lx[row_a], lx[row_b],
        f"{worst['Country_A']} {worst['Year']} ({worst['Sex']})",
        f"{worst['Country_B']} {worst['Year']} ({worst['Sex']})",
        PLOTS / "period_Zx_example.png",
    )

    print("\nDone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
