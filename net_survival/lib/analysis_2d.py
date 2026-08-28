"""Two-dimensional Wasserstein analysis: age *and* cause of death.

The one-dimensional distance treats every death as a point on the age axis.
Two populations can have identical age-at-death distributions and still differ
completely in what people die of, and the one-dimensional distance cannot see
that.  This script puts the deaths on a two-dimensional grid of (age, cause)
and transports mass across both axes, with a fixed penalty ``lambda_cause`` for
moving mass between causes.

Data
----
Cause-of-death counts and exposures come from the Human Cause-of-Death Database
(causesofdeath.org), not from HMD; see
:func:`hmd_download.check_cause_of_death_data`.  Causes are collapsed into four
groups: cancer, cardiovascular disease, external causes, and everything else.

What it produces
----------------
1.  Multi-decrement life tables by country, year and sex, giving life-table
    deaths ``l(x) * m(x)`` split by cause.
2.  The one-dimensional distance on the age marginal and the two-dimensional
    distance on the joint (age, cause) distribution, for every country pair and
    for a range of ``lambda_cause``.
3.  The crossover indicator ``Z(x) = H_A(x) - H_B(x) = -ln(l_A(x)/l_B(x))`` on
    the age marginal, the ages at which it changes sign, and the decomposition

        W1 = (e0_A - e0_B) + 2 * min(P, N),

    over all ages and again assuming no mortality below age 30.
4.  The same crossover diagnostics **within each cause**, on the age
    distribution of that cause's deaths -- two populations can agree on the
    all-cause age pattern while their cancer and cardiovascular deaths cross.
5.  All of the above under the *population* framework, where the deaths at age
    x are the observed counts ``N(x) * m(x)`` straight out of the data rather
    than the life-table deaths ``l(x) * m(x)``.

Run::

    python src/analysis_2d.py
    python src/analysis_2d.py --years 2015 2019 --lambdas 2 5 8
"""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import ot
import pandas as pd
from scipy.stats import wasserstein_distance

import crossover_plots as cp
import lifetable as lt
import vizstyle as vs
from hmd_download import DATA_DIR, check_cause_of_death_data

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PLOTS = ROOT / "plots"

# The abridged age groups of the cause-of-death files, in order.
AGE_GROUPS = {
    "m0": "0", "m1": "1-4", "m5": "5-9", "m10": "10-14", "m15": "15-19",
    "m20": "20-24", "m25": "25-29", "m30": "30-34", "m35": "35-39",
    "m40": "40-44", "m45": "45-49", "m50": "50-54", "m55": "55-59",
    "m60": "60-64", "m65": "65-69", "m70": "70-74", "m75": "75-79",
    "m80": "80-84", "m85": "85-89", "m90": "90-94", "m95p": "95+",
}
AGE_ORDER = list(AGE_GROUPS.values())

DEATH_COLS = ["d0", "d1", "d5", "d10", "d15", "d20", "d25", "d30", "d35",
              "d40", "d45", "d50", "d55", "d60", "d65", "d70", "d75", "d80",
              "d85", "d90", "d95p"]
EXPOSURE_COLS = ["e0", "e1", "e5", "e10", "e15", "e20", "e25", "e30", "e35",
                 "e40", "e45", "e50", "e55", "e60", "e65", "e70", "e75", "e80",
                 "e85", "e90", "e95p"]

# Short cause list of the HCD, collapsed into four groups.
CAUSE_GROUPS = {"S002": "Cancer", "S007": "CVD", "S008": "CVD", "S009": "CVD",
                "S016": "External"}
CAUSE_ORDER = ["Cancer", "CVD", "External", "Rest"]

SEX_NAMES = {1: "Men", 2: "Women"}

COUNTRY_FILES = {
    "FRATNP": ("FRATNP_d_short_idr.csv", "FRATNP_e.csv"),
    "USA": ("USA_d_short_idr.csv", "USA_e.csv"),
}

START_AGES = (0, 30)
SUFFIXES = ("", "_30")


# --------------------------------------------------------------------------
# Age-group helpers
# --------------------------------------------------------------------------

def age_start(label: str) -> int:
    """Lower bound of an age-group label."""
    if label.endswith("+"):
        return int(label[:-1])
    return int(label.split("-")[0]) if "-" in label else int(label)


def age_midpoint(label: str) -> float:
    """Midpoint of an age-group label; the open-ended group gets +2.5."""
    if label == "0":
        return 0.5
    if label.endswith("+"):
        return int(label[:-1]) + 2.5
    low, high = label.split("-")
    return (int(low) + int(high)) / 2


MIDPOINTS = np.array([age_midpoint(a) for a in AGE_ORDER])


# --------------------------------------------------------------------------
# Loading and reshaping
# --------------------------------------------------------------------------

def load_cause_data(years: tuple[int, int], data_dir: Path = DATA_DIR
                    ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load cause-specific death counts and all-cause exposures."""
    first, last = years
    deaths, exposures = [], []
    for country, (death_file, exposure_file) in COUNTRY_FILES.items():
        d = pd.read_csv(data_dir / death_file)
        e = pd.read_csv(data_dir / exposure_file)
        deaths.append(d[["country", "year", "sex", "cause"] + DEATH_COLS])
        exposures.append(e[["country", "year", "sex"] + EXPOSURE_COLS])
    deaths = pd.concat(deaths, ignore_index=True)
    exposures = pd.concat(exposures, ignore_index=True)

    # S000 is the all-cause total and would double-count every death.
    deaths = deaths[(deaths["cause"] != "S000")
                    & deaths["year"].between(first, last)]
    exposures = exposures[exposures["year"].between(first, last)]
    return deaths, exposures


def death_rates(deaths: pd.DataFrame, exposures: pd.DataFrame) -> pd.DataFrame:
    """``m(x) = D(x) / N(x)`` per cause, from counts and exposures."""
    merged = deaths.merge(exposures, on=["country", "year", "sex"],
                          suffixes=("_d", "_e"))
    rates = merged[["country", "year", "sex", "cause"]].copy()
    for d_col, e_col in zip(DEATH_COLS, EXPOSURE_COLS):
        d = pd.to_numeric(merged.get(f"{d_col}_d", merged.get(d_col)),
                          errors="coerce").fillna(0.0)
        n = pd.to_numeric(merged.get(f"{e_col}_e", merged.get(e_col)),
                          errors="coerce").fillna(0.0)
        rates[f"m{d_col[1:]}"] = np.where(n > 0, d / n, 0.0)
    return rates


def to_long(df: pd.DataFrame, value_name: str, source_cols: list[str],
            code_map: dict[str, str]) -> pd.DataFrame:
    """Melt a wide age table into ``country, year, sex, cause, age, <value>``."""
    df = df.copy()
    for col in source_cols:
        if col not in df.columns:
            df[col] = 0.0
        df[col] = pd.to_numeric(df[col].replace(".", 0), errors="coerce").fillna(0.0)

    long = df.melt(
        id_vars=["country", "year", "sex", "cause"],
        value_vars=source_cols,
        var_name="age_code",
        value_name=value_name,
    )
    long["age"] = long["age_code"].map(code_map)
    long["cause"] = long["cause"].map(CAUSE_GROUPS).fillna("Rest")
    long = long.groupby(["country", "year", "sex", "cause", "age"],
                        as_index=False)[value_name].sum()

    # Reinstate every (cause, age) cell so that the joint matrices line up.
    full = pd.MultiIndex.from_product(
        [long["country"].unique(), long["year"].unique(), long["sex"].unique(),
         CAUSE_ORDER, AGE_ORDER],
        names=["country", "year", "sex", "cause", "age"],
    )
    return (long.set_index(["country", "year", "sex", "cause", "age"])
                .reindex(full, fill_value=0.0)
                .reset_index())


def multi_decrement_life_table(long_rates: pd.DataFrame) -> pd.DataFrame:
    """Life-table deaths ``l(x) * m(x)`` by cause, plus ``e0``, per population.

    Standard abridged life table on the all-cause rates, with the resulting
    ``d(x)`` split between causes in proportion to their share of ``m(x)``.
    Deaths sum to one within each country/year/sex.
    """
    starts = np.array([age_start(a) for a in AGE_ORDER], dtype=float)
    n = np.diff(starts, append=starts[-1] + 5.0)
    ax = n / 2.0

    frames = []
    for (country, year, sex), group in long_rates.groupby(["country", "year", "sex"]):
        wide = (group.pivot_table(index="age", columns="cause",
                                  values="death_rate", aggfunc="sum")
                     .reindex(index=AGE_ORDER, columns=CAUSE_ORDER, fill_value=0.0))
        mx_cause = wide.to_numpy(dtype=float)
        mx = mx_cause.sum(axis=1)

        qx = np.clip((n * mx) / (1.0 + (n - ax) * mx), 0.0, 1.0)
        qx[-1] = 1.0                      # close the open-ended age group
        lx = np.concatenate(([1.0], np.cumprod(1.0 - qx)[:-1]))
        dx = lx * qx

        Lx = n * (lx - dx) + ax * dx
        Lx[-1] = lx[-1] / mx[-1] if mx[-1] > 0 else 0.0
        Tx = np.cumsum(Lx[::-1])[::-1]
        e0 = float(Tx[0] / lx[0])

        with np.errstate(invalid="ignore", divide="ignore"):
            share = np.where(mx[:, None] > 0, mx_cause / mx[:, None], 0.0)
        deaths = dx[:, None] * share

        frames.append(pd.DataFrame({
            "country": country, "year": year, "sex": sex,
            "age": np.repeat(AGE_ORDER, len(CAUSE_ORDER)),
            "cause": np.tile(CAUSE_ORDER, len(AGE_ORDER)),
            "deaths": deaths.ravel(),
            "e0": e0,
        }))

    return pd.concat(frames, ignore_index=True)


def observed_deaths_long(deaths: pd.DataFrame) -> pd.DataFrame:
    """Observed death counts ``N(x) * m(x)``, in the same long shape."""
    long = to_long(deaths, "deaths", DEATH_COLS,
                   {c: AGE_GROUPS[f"m{c[1:]}"] for c in DEATH_COLS})
    total = long.groupby(["country", "year", "sex"])["deaths"].transform("sum")
    long["deaths"] = long["deaths"] / total
    long["e0"] = np.nan          # no life table behind these counts
    return long


# --------------------------------------------------------------------------
# Wasserstein distances
# --------------------------------------------------------------------------

def joint_matrix(df: pd.DataFrame) -> np.ndarray:
    """``(n_age, n_cause)`` matrix of death shares, normalised to sum to 1."""
    wide = (df.pivot_table(index="age", columns="cause", values="deaths",
                           aggfunc="sum")
              .reindex(index=AGE_ORDER, columns=CAUSE_ORDER, fill_value=0.0))
    matrix = np.clip(wide.to_numpy(dtype=float), 0.0, None)
    total = matrix.sum()
    if total <= 0:
        raise ValueError("no deaths in this population")
    return matrix / total


def cost_matrix(lambda_cause: float) -> np.ndarray:
    """Cost of moving one unit of mass between two (age, cause) cells."""
    n_age, n_cause = len(AGE_ORDER), len(CAUSE_ORDER)
    age_cost = np.abs(MIDPOINTS[:, None] - MIDPOINTS[None, :])
    cause_cost = lambda_cause * (1.0 - np.eye(n_cause))
    # Kronecker layout matching a row-major flatten of (age, cause).
    return (np.repeat(np.repeat(age_cost, n_cause, axis=0), n_cause, axis=1)
            + np.tile(cause_cost, (n_age, n_age)))


def wasserstein_2d(joint_a: np.ndarray, joint_b: np.ndarray,
                   lambda_cause: float) -> float:
    """Optimal-transport distance on the joint (age, cause) distribution."""
    a = joint_a.ravel()
    b = joint_b.ravel()
    return float(ot.emd2(a / a.sum(), b / b.sum(), cost_matrix(lambda_cause)))


def survival_from_shares(shares: np.ndarray) -> np.ndarray:
    """``l(x) = P(age at death >= x)`` on the abridged grid, with ``l(0) = 1``."""
    return 1.0 - np.concatenate(([0.0], np.cumsum(shares)[:-1]))


# --------------------------------------------------------------------------
# The pairwise comparison
# --------------------------------------------------------------------------

def compare_populations(life_table: pd.DataFrame, lambdas: list[float],
                        framework: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """All country pairs, per year and sex: distances and crossover diagnostics.

    Returns ``(all_cause, by_cause)``.  ``all_cause`` carries one row per pair
    with the 1D and 2D distances plus the age-marginal crossover metrics;
    ``by_cause`` carries one row per pair and cause with the crossover metrics
    of that cause's own age distribution.
    """
    all_cause, by_cause = [], []

    for (year, sex), group in life_table.groupby(["year", "sex"]):
        countries = sorted(group["country"].unique())
        joints = {c: joint_matrix(group[group["country"] == c])
                  for c in countries}
        e0 = {c: group.loc[group["country"] == c, "e0"].iloc[0]
              for c in countries}

        for c1, c2 in combinations(countries, 2):
            margin_1 = joints[c1].sum(axis=1)
            margin_2 = joints[c2].sum(axis=1)
            l1, l2 = survival_from_shares(margin_1), survival_from_shares(margin_2)

            metrics = lt.compare_pair(MIDPOINTS, l1, l2, start_ages=START_AGES,
                                      weight_rule="grid")
            if metrics is None:
                continue
            country_a, country_b = (c2, c1) if metrics.pop("swapped") else (c1, c2)

            row = {
                "framework": framework,
                "country_A": country_a, "country_B": country_b,
                "year": int(year), "sex": SEX_NAMES.get(sex, str(sex)),
                "e0_A": e0[country_a], "e0_B": e0[country_b],
                "mean_age_at_death_A": MIDPOINTS[0] + metrics["ex_A"],
                "mean_age_at_death_B": MIDPOINTS[0] + metrics["ex_B"],
                # scipy's implementation, as a cross-check on the CDF integral
                "W1_age_scipy": float(
                    wasserstein_distance(MIDPOINTS, MIDPOINTS, margin_1, margin_2)),
            }
            row.update(metrics)
            for lam in lambdas:
                row[f"W2d_lambda{lam:g}"] = wasserstein_2d(joints[c1], joints[c2], lam)
            all_cause.append(row)

            # Within-cause age distributions.
            for k, cause in enumerate(CAUSE_ORDER):
                share_1, share_2 = joints[c1][:, k], joints[c2][:, k]
                if share_1.sum() <= 0 or share_2.sum() <= 0:
                    continue
                cause_metrics = lt.compare_pair(
                    MIDPOINTS,
                    survival_from_shares(share_1 / share_1.sum()),
                    survival_from_shares(share_2 / share_2.sum()),
                    start_ages=START_AGES, weight_rule="grid",
                )
                if cause_metrics is None:
                    continue
                a, b = ((c2, c1) if cause_metrics.pop("swapped") else (c1, c2))
                by_cause.append({
                    "framework": framework, "cause": cause,
                    "country_A": a, "country_B": b,
                    "year": int(year), "sex": SEX_NAMES.get(sex, str(sex)),
                    "share_of_deaths_A": float(joints[a][:, k].sum()),
                    "share_of_deaths_B": float(joints[b][:, k].sum()),
                    **cause_metrics,
                })

    return pd.DataFrame(all_cause), pd.DataFrame(by_cause)


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------

def plot_1d_vs_2d(df: pd.DataFrame, lambdas: list[float], path: Path) -> None:
    """The 1D age distance and the 2D (age, cause) distance over time."""
    sexes = [s for s in ("Women", "Men") if s in set(df["sex"])]
    fig, axes = plt.subplots(len(sexes), 1, figsize=(9, 3.4 * len(sexes)),
                             sharex=True, squeeze=False)
    for ax, sex in zip(axes[:, 0], sexes):
        sub = df[df["sex"] == sex].sort_values("year")
        ax.plot(sub["year"], sub["W1"], color=vs.SERIES[0],
                label="1D, age only")
        for k, lam in enumerate(lambdas):
            ax.plot(sub["year"], sub[f"W2d_lambda{lam:g}"],
                    color=vs.SERIES[(k + 1) % len(vs.SERIES)],
                    label=rf"2D, $\lambda$ = {lam:g}")
        ax.set_title(sex)
        ax.set_ylabel("Wasserstein distance")
        ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    axes[-1, 0].set_xlabel("Year")
    axes[0, 0].legend(loc="best", ncol=2)
    pair = f"{df['country_A'].iloc[0]} versus {df['country_B'].iloc[0]}"
    vs.suptitle(fig, f"Adding cause of death lengthens the distance\n{pair}")
    fig.tight_layout()
    vs.savefig(fig, path)


def plot_cause_crossings(by_cause: pd.DataFrame, path: Path) -> None:
    """Crossings of the age distribution within each cause of death."""
    causes = [c for c in CAUSE_ORDER if c in set(by_cause["cause"])]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    positions = np.arange(len(causes))
    frameworks = list(dict.fromkeys(by_cause["framework"]))
    width = 0.8 / len(frameworks)
    for ax, (suffix, label) in zip(axes, [("", "All ages"),
                                          ("_30", "No mortality below age 30")]):
        for k, framework in enumerate(frameworks):
            sub = by_cause[by_cause["framework"] == framework]
            heights = [
                100 * sub.loc[sub["cause"] == c, f"has_crossing{suffix}"].mean()
                for c in causes
            ]
            ax.bar(positions + (k - (len(frameworks) - 1) / 2) * width, heights,
                   width=width * 0.94,
                   color=vs.FRAMEWORK_COLORS.get(framework, vs.SERIES[k]),
                   label=framework)
        ax.set_xticks(positions)
        ax.set_xticklabels(causes)
        ax.set_title(label)
        ax.set_ylim(0, 100)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Pairs with at least one crossing (%)")
    axes[0].legend(loc="upper right")
    vs.suptitle(fig, "Crossings within each cause's own age-at-death distribution")
    fig.tight_layout()
    vs.savefig(fig, path)


def plot_toy_examples(one_d: Path, two_d: Path) -> None:
    """The schematic examples from the paper.

    In one dimension, A and B are mirror images: the same two ages carry the
    same two masses, just swapped, so the distance is driven purely by moving
    mass along the age axis.  In two dimensions, the pair differs by one
    modal age *and* by 0.2 of mass sitting under a different cause, which the
    one-dimensional distance cannot see at all.
    """
    ages = np.arange(0, 101)
    bar = 3.0

    dist_a = np.zeros_like(ages, dtype=float)
    dist_b = np.zeros_like(ages, dtype=float)
    dist_a[10], dist_a[70] = 0.8, 0.2
    dist_b[10], dist_b[70] = 0.2, 0.8

    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.bar(ages - bar / 2, dist_a, width=bar, alpha=0.75, color=vs.SERIES[0],
           label="Distribution A", linewidth=0)
    ax.bar(ages + bar / 2, dist_b, width=bar, alpha=0.75, color=vs.SERIES[1],
           label="Distribution B", linewidth=0)
    ax.set_xlabel("Age")
    ax.set_ylabel("Density")
    ax.set_ylim(0, 1)
    ax.set_title("All-cause age-at-death distributions")
    ax.legend()
    ax.grid(axis="x", visible=False)
    vs.savefig(fig, one_d)

    causes = [
        ("Cause 1", {80: 0.8}, {85: 0.8}),
        ("Cause 2", {60: 0.2}, {}),
        ("Cause 3", {}, {60: 0.2}),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    for ax, (title, mass_a, mass_b) in zip(axes, causes):
        a = np.zeros_like(ages, dtype=float)
        b = np.zeros_like(ages, dtype=float)
        for age, mass in mass_a.items():
            a[age] = mass
        for age, mass in mass_b.items():
            b[age] = mass
        ax.bar(ages - bar / 2, a, width=bar, alpha=0.75, color=vs.SERIES[0],
               label="Distribution A", linewidth=0)
        ax.bar(ages + bar / 2, b, width=bar, alpha=0.75, color=vs.SERIES[1],
               label="Distribution B", linewidth=0)
        ax.set_xlabel("Age")
        ax.set_xlim(-1, 101)
        ax.set_ylim(0, 1)
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Density")
    axes[0].legend()
    vs.suptitle(fig, "The same deaths split by cause")
    fig.tight_layout()
    vs.savefig(fig, two_d)


def plot_joint_distributions(life_table: pd.DataFrame, year: int, sex,
                             path: Path) -> None:
    """The (age, cause) death distributions the 2D distance transports."""
    sub = life_table[(life_table["year"] == year) & (life_table["sex"] == sex)]
    countries = sorted(sub["country"].unique())
    fig, axes = plt.subplots(1, len(countries), figsize=(5.6 * len(countries), 4.6),
                             sharey=True, squeeze=False)
    for ax, country in zip(axes[0], countries):
        joint = joint_matrix(sub[sub["country"] == country])
        bottom = np.zeros(len(AGE_ORDER))
        for k, cause in enumerate(CAUSE_ORDER):
            ax.bar(np.arange(len(AGE_ORDER)), joint[:, k], bottom=bottom,
                   width=0.82, color=vs.SERIES[k], label=cause, linewidth=0)
            bottom = bottom + joint[:, k]
        ax.set_xticks(np.arange(len(AGE_ORDER))[::3])
        ax.set_xticklabels([AGE_ORDER[i] for i in range(0, len(AGE_ORDER), 3)],
                           rotation=45, ha="right")
        ax.set_title(country)
        ax.set_xlabel("Age group")
        ax.grid(axis="x", visible=False)
    axes[0][0].set_ylabel("Share of life-table deaths")
    axes[0][-1].legend(loc="upper left")
    vs.suptitle(fig, f"Age and cause of death, {year}, "
                 f"{SEX_NAMES.get(sex, sex)}")
    fig.tight_layout()
    vs.savefig(fig, path)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--years", nargs=2, type=int, default=(2015, 2019),
                        metavar=("FROM", "TO"))
    parser.add_argument("--lambdas", nargs="+", type=float, default=[2, 5, 8],
                        help="penalties for moving mass between causes")
    parser.add_argument("--toy-examples", action="store_true",
                        help="also redraw the schematic figures of the paper, "
                             "overwriting plots/Toyexample_causes*.png")
    args = parser.parse_args(argv)

    vs.apply_style()
    RESULTS.mkdir(parents=True, exist_ok=True)

    if not check_cause_of_death_data():
        return 1

    print(f"\nLoading cause-of-death data, {args.years[0]}-{args.years[1]} ...")
    deaths, exposures = load_cause_data(tuple(args.years))
    print(f"  {len(deaths):,} death rows, {len(exposures):,} exposure rows, "
          f"countries {sorted(deaths['country'].unique())}")

    print("\n[1] Multi-decrement life tables")
    rates = death_rates(deaths, exposures)
    long_rates = to_long(rates, "death_rate",
                         [f"m{c[1:]}" for c in DEATH_COLS], AGE_GROUPS)
    life_table = multi_decrement_life_table(long_rates)
    life_table.to_csv(RESULTS / "2d_life_tables.csv", index=False)
    totals = life_table.groupby(["country", "year", "sex"])["deaths"].sum()
    print(f"  {len(totals)} populations; life-table deaths sum to "
          f"{totals.min():.6f}-{totals.max():.6f}")
    e0 = (life_table.groupby(["country", "year", "sex"])["e0"].first()
                    .rename("e0").reset_index())
    e0["sex"] = e0["sex"].map(SEX_NAMES).fillna(e0["sex"].astype(str))
    e0.to_csv(RESULTS / "2d_life_expectancy.csv", index=False)
    print("  -> results/2d_life_tables.csv, results/2d_life_expectancy.csv")

    print("\n[2] Observed deaths N(x)*m(x) for the population framework")
    observed = observed_deaths_long(deaths)

    print("\n[3] Distances and crossover diagnostics")
    lt_all, lt_cause = compare_populations(life_table, args.lambdas, "life table")
    pop_all, pop_cause = compare_populations(observed, args.lambdas, "population")
    all_cause = pd.concat([lt_all, pop_all], ignore_index=True)
    by_cause = pd.concat([lt_cause, pop_cause], ignore_index=True)
    all_cause.to_csv(RESULTS / "2d_pairs_all_cause.csv", index=False)
    by_cause.to_csv(RESULTS / "2d_pairs_by_cause.csv", index=False)
    print(f"  {len(all_cause):,} all-cause comparisons -> "
          f"results/2d_pairs_all_cause.csv")
    print(f"  {len(by_cause):,} cause-specific comparisons -> "
          f"results/2d_pairs_by_cause.csv")

    # The CDF integral and scipy must agree on the age marginal.
    gap = (all_cause["W1"] - all_cause["W1_age_scipy"]).abs().max()
    print(f"  max |CDF integral - scipy| on the age marginal: {gap:.2e}")

    print("\n[4] Crossover summaries")
    summary = pd.concat(
        [lt.crossover_summary(all_cause[all_cause["framework"] == f],
                              suffix=suffix, label=f)
         for f in all_cause["framework"].unique() for suffix in SUFFIXES],
        ignore_index=True,
    )
    summary.to_csv(RESULTS / "2d_crossover_summary.csv", index=False)
    show = ["framework", "start_age", "n_pairs", "pct_with_crossing",
            "pct_multiple_crossings", "mean_n_crossings",
            "median_first_crossing_age", "mean_W1", "mean_ex_diff",
            "mean_2min_PN"]
    print(summary[show].to_string(index=False,
                                  float_format=lambda v: f"{v:,.2f}"))

    cause_summary = pd.concat(
        [lt.crossover_summary(by_cause[by_cause["framework"] == f],
                              suffix=suffix, group_cols=["cause"], label=f)
         for f in by_cause["framework"].unique() for suffix in SUFFIXES],
        ignore_index=True,
    )
    cause_summary.to_csv(RESULTS / "2d_crossover_summary_by_cause.csv", index=False)
    print()
    print(cause_summary[["framework", "cause", "start_age", "n_pairs",
                         "pct_with_crossing", "mean_n_crossings",
                         "median_first_crossing_age", "mean_W1",
                         "mean_2min_PN"]]
          .to_string(index=False, float_format=lambda v: f"{v:,.2f}"))
    print("\n  -> results/2d_crossover_summary.csv")
    print("  -> results/2d_crossover_summary_by_cause.csv")

    print("\n[5] Checking W1 = (e0A - e0B) + 2 min(P, N) on the age marginal")
    identity = pd.DataFrame([
        {
            "framework": framework,
            "scope": scope,
            "start_age": 0 if suffix == "" else int(suffix.lstrip("_")),
            "n_pairs": len(frame),
            "max_abs_residual": frame[f"identity_residual{suffix}"].abs().max(),
            "pct_no_crossover": 100.0 * (frame[f"min_PN{suffix}"] < 1e-12).mean(),
        }
        for scope, source in (("all causes", all_cause), ("by cause", by_cause))
        for framework in source["framework"].unique()
        for suffix in SUFFIXES
        for frame in [source[source["framework"] == framework]]
    ])
    identity.to_csv(RESULTS / "2d_identity_check.csv", index=False)
    print(identity.to_string(index=False, float_format=lambda v: f"{v:,.4g}"))
    print("  -> results/2d_identity_check.csv")

    print("\n[6] Figures")
    plot_1d_vs_2d(lt_all, args.lambdas, PLOTS / "2d_distance_over_time.png")
    plot_cause_crossings(by_cause, PLOTS / "2d_cause_crossings.png")
    latest = int(life_table["year"].max())
    plot_joint_distributions(life_table, latest, 2,
                             PLOTS / "2d_joint_distributions.png")

    worst = lt_all.loc[lt_all["min_PN"].idxmax()]
    sub = life_table[(life_table["year"] == worst["year"])
                     & (life_table["sex"].map(SEX_NAMES) == worst["sex"])]
    l_a = survival_from_shares(
        joint_matrix(sub[sub["country"] == worst["country_A"]]).sum(axis=1))
    l_b = survival_from_shares(
        joint_matrix(sub[sub["country"] == worst["country_B"]]).sum(axis=1))
    cp.plot_crossover_example(MIDPOINTS, l_a, l_b,
                       f"{worst['country_A']} {worst['year']} ({worst['sex']})",
                       f"{worst['country_B']} {worst['year']} ({worst['sex']})",
                       PLOTS / "2d_Zx_example.png")

    if args.toy_examples:
        plot_toy_examples(PLOTS / "Toyexample_causes.png",
                          PLOTS / "Toyexample_causes_2d.png")

    print("\nDone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
