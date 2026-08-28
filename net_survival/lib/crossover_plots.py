"""Figures shared by the period and cohort one-dimensional analyses.

Every function takes a frame of pairwise results as produced by
:func:`lifetable.run_pairs` and writes a single PNG.  The ``suffix`` arguments
select the age range: ``""`` for all ages, ``"_30"`` for the variant that
assumes no mortality below age 30.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

import lifetable as lt
import vizstyle as vs

AGE_PANELS = [("", "All ages"), ("_30", "No mortality below age 30")]


def scatter_sample(df: pd.DataFrame, n: int = 8000, seed: int = 0) -> pd.DataFrame:
    """Thin a frame down before scattering it, so the PNG stays legible."""
    return df.sample(n, random_state=seed) if len(df) > n else df


def plot_gap_vs_w1(df: pd.DataFrame, path: Path, title: str,
                   panel_col: str = "Sex") -> None:
    """Life-expectancy gap against Wasserstein distance, one panel per group."""
    groups = [g for g in ("Women", "Men", "Both") if g in set(df[panel_col])]
    groups = groups or sorted(df[panel_col].unique())
    fig, axes = plt.subplots(1, len(groups), figsize=(5.2 * len(groups), 4.6),
                             sharex=True, sharey=True, squeeze=False)
    limit = max(df["W1"].max(), df["ex_diff"].max()) * 1.05
    for ax, group in zip(axes[0], groups):
        sub = df[df[panel_col] == group]
        point = scatter_sample(sub)
        ax.scatter(point["ex_diff"], point["W1"], s=9, alpha=0.35,
                   color=vs.SEX_COLORS.get(group, vs.SERIES[0]),
                   edgecolors="none", rasterized=True)
        ax.plot([0, limit], [0, limit], color=vs.INK_MUTED, linewidth=1.2,
                linestyle=(0, (4, 3)), zorder=3)
        r, _ = pearsonr(sub["ex_diff"], sub["W1"])
        vs.annotate(ax, f"r = {r:.3f}\nn = {len(sub):,}")
        ax.set_title(str(group))
        ax.set_xlabel("Life-expectancy gap (years)")
    axes[0][0].set_ylabel("Wasserstein distance $W_1$ (years)")
    vs.suptitle(fig, f"{title}\nPoints sit above the dashed identity line by exactly "
                 r"$2\min(P,N)$")
    fig.tight_layout()
    vs.savefig(fig, path)


def plot_crossing_share_by_year(frames: dict[str, pd.DataFrame], path: Path,
                                year_col: str = "Year",
                                title: str = "Crossings are the rule, not "
                                             "the exception") -> None:
    """Share of comparisons with at least one crossing, over time."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, (suffix, label) in zip(axes, AGE_PANELS):
        for name, frame in frames.items():
            share = frame.groupby(year_col)[f"has_crossing{suffix}"].mean().mul(100)
            color = vs.FRAMEWORK_COLORS.get(name, vs.SERIES[0])
            ax.plot(share.index, share.values, color=color, label=name)
            ax.annotate(name, (share.index[-1], share.values[-1]),
                        xytext=(4, 0), textcoords="offset points",
                        color=color, fontsize=9, va="center")
        ax.set_title(label)
        ax.set_xlabel(year_col)
        ax.set_ylim(0, 100)
        ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
        low, high = ax.get_xlim()
        ax.set_xlim(low, high + 0.18 * (high - low))
    axes[0].set_ylabel("Pairs with at least one crossing (%)")
    axes[0].legend(loc="lower left")
    vs.suptitle(fig, title)
    fig.tight_layout()
    vs.savefig(fig, path)


def plot_first_crossing_age(frames: dict[str, pd.DataFrame], path: Path,
                            max_age: int = 111) -> None:
    """Where the first crossing of the two survival curves sits."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    bins = np.arange(0, max_age + 5, 5)
    for ax, (suffix, label) in zip(axes, AGE_PANELS):
        for name, frame in frames.items():
            values = frame[f"first_crossing_age{suffix}"].dropna()
            if values.empty:
                continue
            color = vs.FRAMEWORK_COLORS.get(name, vs.SERIES[0])
            ax.hist(values, bins=bins, density=True, histtype="stepfilled",
                    alpha=0.4, color=color, label=name)
            ax.hist(values, bins=bins, density=True, histtype="step",
                    linewidth=2, color=color)
            ax.axvline(values.median(), color=color, linewidth=1.2,
                       linestyle=(0, (3, 3)))
        ax.set_title(label)
        ax.set_xlabel("Age at the first crossing of the two curves")
    axes[0].set_ylabel("Density")
    axes[0].legend(loc="upper left")
    vs.suptitle(fig, "Age at the first crossing of the two survival curves "
                 "(dashed line: median)")
    fig.tight_layout()
    vs.savefig(fig, path)


def plot_n_crossings(frames: dict[str, pd.DataFrame], path: Path,
                     max_shown: int = 6) -> None:
    """Distribution of the number of crossings per comparison."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    positions = np.arange(max_shown + 1)
    n_series = len(frames)
    width = 0.8 / n_series
    for ax, (suffix, label) in zip(axes, AGE_PANELS):
        for k, (name, frame) in enumerate(frames.items()):
            offset = (k - (n_series - 1) / 2) * width
            counts = frame[f"n_crossings{suffix}"].clip(upper=max_shown)
            share = counts.value_counts(normalize=True).sort_index() * 100
            heights = [share.get(p, 0.0) for p in positions]
            ax.bar(positions + offset, heights, width=width * 0.94,
                   color=vs.FRAMEWORK_COLORS.get(name, vs.SERIES[k]), label=name)
        ax.set_xticks(positions)
        ax.set_xticklabels([str(p) for p in positions[:-1]] + [f"{max_shown}+"])
        ax.set_title(label)
        ax.set_xlabel("Number of crossings")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Share of comparisons (%)")
    axes[0].legend(loc="upper right")
    vs.suptitle(fig, "How often the two survival curves cross")
    fig.tight_layout()
    vs.savefig(fig, path)


def plot_advantage(frames: dict[str, pd.DataFrame], path: Path,
                   material: float = 0.05) -> None:
    """Counting crossings against pricing them.

    Panel (a) puts the share of pairs with any crossing next to the share whose
    crossings are material, that is where the runs outside the leading one
    command more than ``material`` of $W_1$.  Panel (b) shows why the two differ
    so much: among pairs that do cross, the reversal share piles up against
    zero.  Panel (c) plots the effective number of advantage regimes against the
    reversal share, which is where the two indicators part company --- with a
    single crossing they are equivalent, with several they are not.
    """
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.4))
    names = list(frames)

    ax = axes[0]
    width = 0.38
    at = np.arange(len(names))
    any_x = [100 * (frames[n]["n_crossings"] > 0).mean() for n in names]
    mat_x = [100 * (frames[n]["reversal_share"] > material).mean() for n in names]
    ax.bar(at - width / 2, any_x, width, label="any crossing",
           color=vs.INK_MUTED)
    ax.bar(at + width / 2, mat_x, width,
           label=f"reversal share above {material:.0%}",
           color=vs.DIVERGING_HIGH)
    for x, (a, m) in enumerate(zip(any_x, mat_x)):
        ax.annotate(f"{a:.0f}", (x - width / 2, a), ha="center", va="bottom",
                    fontsize=9, color=vs.INK_SECONDARY)
        ax.annotate(f"{m:.0f}", (x + width / 2, m), ha="center", va="bottom",
                    fontsize=9, color=vs.INK_SECONDARY)
    ax.set_xticks(at)
    ax.set_xticklabels(names)
    ax.set_ylabel("Share of comparisons (%)")
    ax.set_title("(a) Crossings counted and crossings priced")
    ax.legend(loc="upper left")
    ax.grid(axis="x", visible=False)

    ax = axes[1]
    for k, name in enumerate(names):
        crossing = frames[name][frames[name]["n_crossings"] > 0]
        ax.hist(crossing["reversal_share"], bins=np.linspace(0, 1, 41),
                histtype="step", linewidth=1.8, density=True,
                color=vs.FRAMEWORK_COLORS.get(name, vs.SERIES[k]), label=name)
    ax.axvline(material, color=vs.BASELINE, linewidth=1.2,
               linestyle=(0, (4, 3)))
    ax.set_xlabel("Reversal share $2\\min(P,N)/W_1$")
    ax.set_ylabel("Density")
    ax.set_title("(b) Among pairs that do cross")
    ax.legend(loc="upper right")

    ax = axes[2]
    base = frames[names[0]]
    point = scatter_sample(base[base["n_crossings"] > 0], n=6000)
    single = point["n_crossings"] == 1
    ax.scatter(point.loc[single, "reversal_share"],
               point.loc[single, "advantage_regimes"], s=5, alpha=0.35,
               color=vs.SERIES[0], label="one crossing", linewidths=0)
    ax.scatter(point.loc[~single, "reversal_share"],
               point.loc[~single, "advantage_regimes"], s=5, alpha=0.35,
               color=vs.DIVERGING_HIGH, label="several", linewidths=0)
    ax.set_xlabel("Reversal share $2\\min(P,N)/W_1$")
    ax.set_ylabel("Advantage regimes $\\Psi$")
    ax.set_title(f"(c) {names[0]}: $\\Psi$ against the reversal share")
    ax.legend(loc="upper left", markerscale=3)

    vs.suptitle(fig, "A crossing is only as important as the survivorship "
                     "area it commands")
    fig.tight_layout()
    vs.savefig(fig, path)


def plot_excess_vs_gap(df: pd.DataFrame, path: Path,
                       gap_label: str = "$e_0$ gap (years)") -> None:
    """The crossover penalty 2*min(P,N) against the life-expectancy gap."""
    frame = pd.DataFrame({
        "gap": df["ex_diff"],
        "penalty": 2 * df["min_PN"],
        "share": 100 * 2 * df["min_PN"] / df["W1"].replace(0, np.nan),
    })
    point = scatter_sample(frame)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    axes[0].scatter(point["gap"], point["penalty"], s=9, alpha=0.35,
                    color=vs.SERIES[0], edgecolors="none", rasterized=True)
    axes[0].set_ylabel(r"$2\min(P,N)$ (years)")
    axes[0].set_title("Absolute penalty")

    axes[1].scatter(point["gap"], point["share"], s=9, alpha=0.35,
                    color=vs.SERIES[1], edgecolors="none", rasterized=True)
    axes[1].set_ylabel(r"$2\min(P,N)\,/\,W_1$ (%)")
    axes[1].set_title("Relative penalty")

    for ax in axes:
        ax.set_xlabel(gap_label)
    vs.suptitle(fig, "How much of the Wasserstein distance the life-expectancy gap "
                 "misses")
    fig.tight_layout()
    vs.savefig(fig, path)


def plot_crossover_example(ages, lx_a, lx_b, label_a: str, label_b: str, path: Path,
                    curve_label: str = "$l(x)$") -> None:
    """Survivorship curves and the matching Z(x) for one illustrative pair."""
    ages = np.asarray(ages)
    lx_a = np.asarray(lx_a, dtype=float)
    lx_b = np.asarray(lx_b, dtype=float)
    D = lt.cumulative_hazard_difference(lx_a, lx_b)
    crossings = lt.sign_change_ages(ages, D)

    fig, axes = plt.subplots(2, 1, figsize=(8.5, 7.2), sharex=True)

    axes[0].plot(ages, lx_a, color=vs.SERIES[0], label=label_a)
    axes[0].plot(ages, lx_b, color=vs.SERIES[1], label=label_b)
    axes[0].fill_between(ages, lx_a, lx_b, where=lx_a >= lx_b,
                         color=vs.SERIES[0], alpha=0.13, linewidth=0)
    axes[0].fill_between(ages, lx_a, lx_b, where=lx_a < lx_b,
                         color=vs.SERIES[1], alpha=0.13, linewidth=0)
    axes[0].set_ylabel(curve_label)
    axes[0].legend(loc="lower left")
    axes[0].set_title("Survivorship functions")

    axes[1].axhline(0, color=vs.BASELINE, linewidth=1.2)
    axes[1].plot(ages, D, color=vs.INK_PRIMARY, linewidth=2)
    axes[1].fill_between(ages, D, 0, where=D > 0, color=vs.DIVERGING_HIGH,
                         alpha=0.25, linewidth=0)
    axes[1].fill_between(ages, D, 0, where=D < 0, color=vs.DIVERGING_LOW,
                         alpha=0.25, linewidth=0)
    axes[1].set_ylabel("$Z(x) = H_A(x) - H_B(x)$")
    axes[1].set_xlabel("Age")
    axes[1].set_title("Crossover indicator: $Z(x) < 0$ where A survives better")

    for age in crossings:
        for ax in axes:
            ax.axvline(age, color=vs.INK_MUTED, linewidth=1,
                       linestyle=(0, (3, 3)), zorder=0)
        axes[1].annotate(str(age), (age, 0), xytext=(3, 6),
                         textcoords="offset points", fontsize=9,
                         color=vs.INK_SECONDARY)

    note = ("no sign change" if not crossings
            else f"sign changes at ages {', '.join(str(a) for a in crossings)}")
    vs.annotate(axes[1], note, loc="lower left")
    vs.suptitle(fig, f"{label_a} versus {label_b}")
    fig.tight_layout()
    vs.savefig(fig, path)


def plot_w1_vs_mean_age(frames: dict[str, pd.DataFrame], path: Path,
                        year_col: str = "Year") -> None:
    """W1 against the gap in mean age at death, under both frameworks.

    The mean age at death of the *life-table* death distribution is life
    expectancy; the mean of the *observed* ``N(x) m(x)`` distribution is the
    mean age at death actually recorded in that year.  Both are the first moment
    of the distribution whose survival curve W1 integrates, so in each framework
    the two quantities are directly comparable -- and W1 exceeds the gap by
    exactly ``2 min(P, N)``.
    """
    names = list(frames)
    fig, axes = plt.subplots(1, len(names) + 1,
                             figsize=(4.6 * (len(names) + 1), 4.5))

    limit = max(max(f["W1"].max(), f["ex_diff"].max()) for f in frames.values())
    limit *= 1.05

    for ax, name in zip(axes, names):
        frame = frames[name]
        color = vs.FRAMEWORK_COLORS.get(name, vs.SERIES[0])
        point = scatter_sample(frame)
        ax.scatter(point["ex_diff"], point["W1"], s=9, alpha=0.35, color=color,
                   edgecolors="none", rasterized=True)
        ax.plot([0, limit], [0, limit], color=vs.INK_MUTED, linewidth=1.2,
                linestyle=(0, (4, 3)), zorder=3)
        r, _ = pearsonr(frame["ex_diff"], frame["W1"])
        gap = (frame["W1"] - frame["ex_diff"]).mean()
        vs.annotate(ax, f"r = {r:.4f}\nn = {len(frame):,}\n"
                        rf"mean $2\min(P,N)$ = {gap:.2f} y")
        ax.set_xlim(0, limit)
        ax.set_ylim(0, limit)
        ax.set_xlabel("Gap in mean age at death (years)")
        ax.set_title(f"{name}\n"
                     + ("mean = $e_0$" if name == "life table"
                        else "mean of the observed $N(x)m(x)$"))
    axes[0].set_ylabel("Wasserstein distance $W_1$ (years)")

    ax = axes[-1]
    for name, frame in frames.items():
        by_year = (frame.groupby(year_col)[["ex_diff", "W1"]]
                        .apply(lambda g: pearsonr(g["ex_diff"], g["W1"])[0]))
        color = vs.FRAMEWORK_COLORS.get(name, vs.SERIES[0])
        ax.plot(by_year.index, by_year.values, color=color, label=name)
        ax.annotate(name, (by_year.index[-1], by_year.values[-1]),
                    xytext=(4, 0), textcoords="offset points", color=color,
                    fontsize=9, va="center")
    ax.set_xlabel(year_col)
    ax.set_ylabel("Pearson $r$ within the year")
    ax.set_title("Correlation over time")
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    low, high = ax.get_xlim()
    ax.set_xlim(low, high + 0.22 * (high - low))
    ax.legend(loc="center left")

    vs.suptitle(fig, "Wasserstein distance against the gap in mean age at death")
    fig.tight_layout()
    vs.savefig(fig, path)


def plot_kl_jaccard(df: pd.DataFrame, path: Path) -> None:
    """The two alternative distances carried over from the original notebook."""
    point = scatter_sample(df)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, column, label, color in (
        (axes[0], "KL", "Kullback-Leibler divergence", vs.SERIES[0]),
        (axes[1], "Jaccard", "Jaccard distance", vs.SERIES[1]),
    ):
        ax.scatter(point["W1"], point[column], s=9, alpha=0.35, color=color,
                   edgecolors="none", rasterized=True)
        r, _ = pearsonr(df["W1"], df[column])
        vs.annotate(ax, f"r = {r:.2f}")
        ax.set_xlabel("Wasserstein distance $W_1$")
        ax.set_ylabel(label)
        ax.set_title(label)
    vs.suptitle(fig, "Alternative distances against $W_1$")
    fig.tight_layout()
    vs.savefig(fig, path)
