"""Draw the figures in the format of the Vienna Yearbook of Population Research.

Same data as ``make_all_figures.py``. Figure 4 was redesigned for this version
(panels a, b and d); the other figures have the same content. The layout follows
the journal's author guidelines:

* at most 12.8 x 20.5 cm, drawn at final size, so 8 pt in the file is 8 pt in
  print;
* at most two columns of graphs;
* vector files (EPS for the journal, PDF for pdfLaTeX), written directly by
  matplotlib and not converted. EPS has no transparency, so everything is opaque;
* line styles, markers and hatches in addition to colour, so that the figures
  can be read in black and white.

Run::

    python scripts/make_vypr_figures.py
    python scripts/make_vypr_figures.py --only 1 S2
"""

from __future__ import annotations

import argparse

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from scipy.stats import pearsonr, spearmanr

import paths
import pubstyle as ps

import figure1_mechanism as f1
import figure2_crossing_profile as f2
import figure4_signed_le as f4
import figureC1_crossing_share as fc
import figureD1_other_measures as fd
import lifetable as lt
from hmd_download import load_period_lifetables

OUT = paths.ROOT / "VYPR" / "figures"
CM = 1 / 2.54
WIDTH = 12.8 * CM
SMALL = 7
DASH = (0, (4, 1.6))
DOT = (0, (1.2, 1.2))
RULE = dict(color=ps.INK_SOFT, linewidth=0.7, linestyle=(0, (4, 3)))
POINTS = dict(s=1.3, edgecolors="none")


def apply() -> None:
    ps.apply()
    mpl.rcParams.update({
        "savefig.bbox": None,           # keep the exact size
        "font.sans-serif": ["Arial", "Liberation Sans", "Nimbus Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Liberation Sans",
        "mathtext.it": "Liberation Sans:italic",
        "mathtext.bf": "Liberation Sans:bold",
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": SMALL, "ytick.labelsize": SMALL,
        "legend.fontsize": SMALL, "legend.handlelength": 2.4,
        "legend.labelspacing": 0.35,
        "legend.frameon": True, "legend.framealpha": 1.0,
        "legend.facecolor": "white", "legend.edgecolor": "none",
        "legend.borderpad": 0.2,
        "axes.linewidth": 0.6, "axes.titlepad": 4, "axes.labelpad": 2.5,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "grid.linewidth": 0.4, "lines.linewidth": 1.2,
        "hatch.linewidth": 0.5,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def tint(colour: str, strength: float) -> tuple:
    """The opaque colour that ``colour`` at this opacity gives on white."""
    return tuple(1 - strength * (1 - c) for c in to_rgb(colour))


def panel(ax, letter: str, text: str) -> None:
    ax.set_title(f"({letter}) {text}", loc="left")


def canvas(height_cm: float, *args, **kwargs):
    return plt.subplots(*args, figsize=(WIDTH, height_cm * CM),
                        layout="constrained", **kwargs)


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.eps", metadata={"Creator": ""})
    fig.savefig(OUT / f"{name}.pdf",
                metadata={"Creator": None, "Producer": None, "CreationDate": None})
    plt.close(fig)
    width, height = fig.get_size_inches() * 2.54
    print(f"  {name}: {width:.1f} x {height:.1f} cm")


# ----------------------------------------------------------------- main text

def figure_1(name: str) -> None:
    index, ages, lx = lt.survivorship_matrix(load_period_lifetables())
    names = {**f1.PLAIN, ("GBRCENW", "Both", 1849): "England and Wales"}
    fig, axes = canvas(15.5, 3, 2)
    letters = iter("abcdef")
    lettering = {(r, c): next(letters) for r in range(3) for c in range(2)}

    for c, (ka, kb) in enumerate([f1.NO_CROSS, f1.CROSS]):
        la, lb = lx[index.get_loc(ka)], lx[index.get_loc(kb)]
        if lb[1:].sum() > la[1:].sum():
            ka, kb, la, lb = kb, ka, lb, la
        res = lt.compare_survival(ages, la, lb)
        Z = lt.cumulative_hazard_difference(la, lb)

        ax = axes[0, c]
        ax.plot(ages, lt.dx_from_lx(la), color=ps.AHEAD, label=names[ka])
        ax.plot(ages, lt.dx_from_lx(lb), color=ps.BEHIND, linestyle=DASH,
                label=names[kb])
        ax.set_ylabel("$d(x)$")
        ax.legend(loc=f1.LEGEND_CORNER[c])
        panel(ax, lettering[0, c], f1.COLUMNS[0])

        ax = axes[1, c]
        ax.fill_between(ages, la, lb, where=la >= lb, linewidth=0,
                        color=tint(ps.AHEAD, 0.20), label="$l_A > l_B$")
        if (la < lb).any():
            ax.fill_between(ages, la, lb, where=la < lb, linewidth=0,
                            facecolor=tint(ps.BEHIND, 0.20), hatch="//////",
                            edgecolor=tint(ps.BEHIND, 0.60),
                            label="$l_A < l_B$")
            ax.legend(loc="lower left")
        ax.plot(ages, la, color=ps.AHEAD)
        ax.plot(ages, lb, color=ps.BEHIND, linestyle=DASH)
        ax.set_ylabel("$l(x)$")
        x, y, ha, va = f1.STATS_CORNER[c]
        ax.text(x, y,
                f"$\\Delta e_0$ = {res['ex_diff']:.2f} years\n"
                f"$W_1$ = {res['W1']:.2f} years\n"
                f"2 min($P$, $N$) = {2 * res['min_PN']:.2f} years\n"
                f"$\\Lambda$ = {res['reversal_share']:.3f}, "
                f"$\\Psi$ = {res['advantage_regimes']:.2f}",
                transform=ax.transAxes, ha=ha, va=va, fontsize=SMALL,
                color=ps.INK_SOFT, linespacing=1.4)
        panel(ax, lettering[1, c], f1.COLUMNS[1])

        ax = axes[2, c]
        ax.fill_between(ages, Z, 0, where=Z < 0, linewidth=0,
                        color=tint(ps.AHEAD, 0.20))
        if (Z > 0).any():
            ax.fill_between(ages, Z, 0, where=Z > 0, linewidth=0,
                            facecolor=tint(ps.BEHIND, 0.20), hatch="//////",
                            edgecolor=tint(ps.BEHIND, 0.60))
        ax.axhline(0, color=ps.RULE, linewidth=0.7)
        ax.plot(ages, Z, color=ps.INK)
        crossings = lt.sign_change_ages(ages, Z)
        for age in crossings:
            ax.axvline(age, **RULE)
            ax.annotate(f"age {age}", (age, 0), xytext=(3, 4),
                        textcoords="offset points", fontsize=SMALL)
        ax.margins(y=0.10)
        ax.text(0.03, 0.05,
                f"{len(crossings)} sign change" if crossings
                else "no sign change",
                transform=ax.transAxes, fontsize=SMALL, color=ps.INK_SOFT)
        ax.set_ylabel("$Z(x)$")
        for row in range(3):
            axes[row, c].set_xticks(range(0, 101, 20))
        ax.set_xlabel("Age")
        panel(ax, lettering[2, c], f1.COLUMNS[2])
    save(fig, name)


def figure_2(name: str) -> None:
    df = paths.result("period_cross_country.csv")
    fig, axes = canvas(6.6, 1, 2)
    positions, width = np.arange(f2.MAX_SHOWN + 1), 0.38
    styles = [dict(facecolor=ps.BLUE, edgecolor=ps.BLUE),
              dict(facecolor=tint(ps.VERMILLION, 0.35), edgecolor=ps.VERMILLION,
                   hatch="//////")]
    bins = np.arange(0, f2.AGE_MAX + 6, 5)

    for k, (suffix, label, colour) in enumerate(f2.AGE_RANGES):
        counts = df[f"n_crossings{suffix}"].clip(upper=f2.MAX_SHOWN)
        share = counts.value_counts(normalize=True) * 100
        axes[0].bar(positions + (k - 0.5) * width,
                    [share.get(p, 0.0) for p in positions], width=width * 0.9,
                    linewidth=0.5, label=label, **styles[k])
        first = df[f"first_crossing_age{suffix}"].dropna()
        if k == 0:
            axes[1].hist(first, bins=bins, density=True, histtype="stepfilled",
                         color=tint(colour, 0.25), linewidth=0)
        axes[1].hist(first, bins=bins, density=True, histtype="step",
                     color=colour, linewidth=1.2, linestyle=["-", DASH][k])
        median = first.median()
        # the two medians are close together: lines and labels at two heights
        top = [0.80, 0.62][k]
        axes[1].axvline(median, ymax=top, color=colour, linewidth=0.8,
                        linestyle=DOT)
        axes[1].annotate(f"median {median:.0f}", (median, top),
                         xycoords=("data", "axes fraction"), xytext=(3, 0),
                         textcoords="offset points", va="top", fontsize=SMALL,
                         color=colour)

    axes[0].set_xticks(positions,
                       [str(p) for p in positions[:-1]] + [f"{f2.MAX_SHOWN}+"])
    axes[0].set_xlabel("Number of crossings")
    axes[0].set_ylabel("Share of comparisons (%)")
    panel(axes[0], "a", "How often the curves cross")
    axes[1].set_xlim(0, f2.AGE_MAX)
    axes[1].set_xlabel("Age at the first crossing")
    axes[1].set_ylabel("Density")
    panel(axes[1], "b", "Where the first crossing falls")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center",
               ncol=2)
    save(fig, name)


def figure_3(name: str) -> None:
    df = paths.result("period_cross_country.csv")
    point = df.sample(9000, random_state=0)
    fig, axes = canvas(6.0, 1, 2)
    axes[0].scatter(point["ex_diff"], 2 * point["min_PN"], color=ps.BLUE,
                    **POINTS)
    axes[0].set_ylabel("2 min($P$, $N$) (years)")
    panel(axes[0], "a", "In years")
    axes[1].scatter(point["ex_diff"], 100 * point["reversal_share"],
                    color=ps.VERMILLION, **POINTS)
    edges = df["ex_diff"].quantile([0, .25, .5, .75, 1.0]).to_numpy()
    for k, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        mean = 100 * df.loc[df["ex_diff"].between(lo, hi), "reversal_share"].mean()
        axes[1].plot([lo, hi], [mean] * 2, color=ps.INK, linewidth=1.8,
                     solid_capstyle="butt", zorder=4,
                     label="Mean by quartile of $\\Delta e_0$" if k == 0 else None)
    axes[1].set_ylabel("Reversal share $\\Lambda$ (%)")
    axes[1].legend(loc="upper right")
    panel(axes[1], "b", "As a share of $W_1$")
    for ax in axes:
        ax.set_xlabel("Gap in life expectancy at birth (years)")
        ax.grid(False)
    save(fig, name)


def figure_4(name: str) -> None:
    """Read from left to right and top to bottom: the same mortality
    differences in the two decompositions (a, b), why they differ (c), and the
    average over all pairs with offsetting parts (d)."""
    by_age = paths.result("signed_examples_by_age.csv")
    ex = by_age[by_age["example"] == f4.DEFAULT_EXAMPLE]
    age = ex["age"].to_numpy()
    crossing = age[np.r_[False, np.diff(ex["sigma"].to_numpy()) != 0]]
    fig, axes = canvas(13.5, 2, 2)

    # (a), (b): colour and hatch show who has the higher mortality at an age,
    # which is the same in both panels; only the direction of the bars changes.
    higher = ex["Ce"].to_numpy() < 0
    old = age >= 60
    groups = [(higher, dict(facecolor=tint(ps.VERMILLION, 0.35),
                            edgecolor=ps.VERMILLION, hatch="//////"),
               "US mortality higher"),
              (~higher, dict(facecolor=ps.BLUE, edgecolor=ps.BLUE),
               "US mortality lower")]
    for ax, letter, column, symbol, title in [
            (axes[0, 0], "a", "Ce", "$\\Delta e_0$",
             "Contributions to $\\Delta e_0$"),
            (axes[0, 1], "b", "CW", "$W_1$", "Contributions to $W_1$")]:
        value = ex[column].to_numpy()
        for mask, style, label in groups:
            ax.fill_between(np.append(age, age[-1] + 1) - 0.5,
                            np.append(np.where(mask, value, 0), 0), 0,
                            step="post", linewidth=0.5, label=label, **style)
        ax.axhline(0, color=ps.RULE, linewidth=0.7)
        young, rest = value[~old].sum(), value[old].sum()
        signed = lambda v: f"{v:+.2f}".replace("-", "\u2212")
        ax.text(31, -0.115 if young < 0 else 0.065,
                f"below age 60:\n{signed(young)} years", ha="center",
                va="center", fontsize=SMALL)
        ax.text(84, 0.135, f"ages 60 and above:\n{signed(rest)} years",
                ha="center", va="center", fontsize=SMALL)
        ax.text(0.97, 0.05, f"Sum: {symbol} = {value.sum():.2f} years",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=8)
        ax.set_ylim(-0.30, 0.30)
        ax.set_ylabel("Contribution (years)")
        ax.legend(loc="upper right")
        panel(ax, letter, title)

    ax = axes[1, 0]
    ax.plot(age, ex["e_A"], color=ps.INK, label="$e_A(x)$")
    ax.plot(age, ex["etilde_A"], color=ps.VERMILLION, linestyle=DASH,
            label="$e_A^{s}(x)$")
    ax.axhline(0, color=ps.RULE, linewidth=0.7)
    for x in crossing:
        ax.axvline(x, **RULE)
        ax.text(x + 2, -58, f"crossing\nat age {x}", fontsize=SMALL, va="bottom")
    ax.set_ylabel("Years")
    ax.legend(loc="upper right")
    panel(ax, "c", "Life expectancy at age $x$, US men")
    for ax in (axes[0, 0], axes[0, 1], axes[1, 0]):
        ax.set_xticks(range(0, 101, 20))
        ax.set_xlabel("Age")

    # (d): the two parts of W1 are stacked, so the full bar is W1
    sub = paths.result("signed_crossing_by_age.csv")
    sub = sub[sub["comparison"] == "cross-country"]
    bands = list(dict.fromkeys(sub["age_band"]))
    table = sub.pivot(index="age_band", columns="quantity",
                      values="mean_contribution").loc[bands]
    assert np.allclose(table["gap"] + table["2min(P,N)"], table["W1"], atol=1e-6)
    ax = axes[1, 1]
    x = np.arange(len(bands))
    ax.bar(x, table["gap"], width=0.7, linewidth=0.7, facecolor=ps.INK_SOFT,
           edgecolor=ps.INK_SOFT, label="$\\Delta e_0$")
    ax.bar(x, table["2min(P,N)"], bottom=table["gap"], width=0.7, linewidth=0.7,
           facecolor="white", edgecolor=ps.INK_SOFT, hatch="//////",
           label="2 min($P$, $N$)")
    for i, total in enumerate(table["W1"]):
        ax.text(i, total + 0.008, f"{total:.2f}", ha="center", va="bottom",
                fontsize=SMALL)
    ax.set_ylim(0, 0.60)
    ax.set_xticks(x, [b.replace("-", "–") for b in bands])
    ax.set_xlabel("Age group")
    ax.set_ylabel("Mean contribution (years)")
    ax.legend(loc="upper left", title="Full bar: $W_1$", title_fontsize=SMALL,
              alignment="left", reverse=True)
    panel(ax, "d", "Average over pairs with $\\Lambda$ > 0.05")
    save(fig, name)


# ----------------------------------------------------- supplementary material

def figure_s1(name: str) -> None:
    frames = fc.load()
    styles = {"life table": "-", "constant birth": DOT, "population": DASH}
    fig, axes = canvas(6.4, 1, 2, sharey=True)
    for ax, letter, suffix, title in zip(
            axes, "ab", ["", "_30"], ["All ages", "No mortality below age 30"]):
        for framework, frame in frames.items():
            share = frame.groupby("Year")[f"has_crossing{suffix}"].mean() * 100
            ax.plot(share.index, share, color=fc.FRAMEWORKS[framework][1],
                    linestyle=styles[framework], label=framework.capitalize())
        ax.set_xlabel("Year")
        ax.set_ylim(0, 100)
        ax.set_xticks(range(1990, 2021, 10))
        panel(ax, letter, title)
    axes[0].set_ylabel("Comparisons with a crossing (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center",
               ncol=3)
    save(fig, name)


def figure_s2(name: str) -> None:
    # the column "Jaccard" holds the non-overlap index 1 - J
    df = paths.result("period_cross_country.csv")
    df = df.merge(fd.modal_density(), on=["Country_A", "Sex", "Year"], how="left")
    tv = (df["modal_density"] * df["W1"]).clip(upper=1.0)
    df["approx_error"] = 2 * tv / (1 + tv) - df["Jaccard"]
    point = df.sample(fd.SAMPLE, random_state=0)

    fig = plt.figure(figsize=(WIDTH, 11.6 * CM), layout="constrained")
    grid = fig.add_gridspec(2, 4)
    panels = [
        (grid[0, :2], "a", "Non-overlap index", "Jaccard", ps.BLUE,
         "Non-overlap index $1-J$"),
        (grid[0, 2:], "b", "Error of the approximation", "approx_error",
         ps.GREEN, "Approximated minus actual $1-J$"),
        (grid[1, 1:3], "c", "Kullback–Leibler divergence", "KL", ps.VERMILLION,
         "Kullback–Leibler divergence")]
    for cell, letter, title, column, colour, ylabel in panels:
        ax = fig.add_subplot(cell)
        ax.scatter(point["W1"], point[column], color=colour, **POINTS)
        ax.set_xlabel("Wasserstein distance $W_1$ (years)")
        ax.set_ylabel(ylabel)
        ax.grid(False)
        panel(ax, letter, title)
        if column == "approx_error":
            ax.axhline(0, color=ps.INK_SOFT, linewidth=0.7)
            note = (f"mean {df[column].mean():.3f}\n"
                    f"mean absolute {df[column].abs().mean():.3f}")
            where = (0.97, 0.05, "right", "bottom")
        else:
            note = (f"$r$ = {pearsonr(df['W1'], df[column])[0]:.3f}\n"
                    f"$\\rho$ = {spearmanr(df['W1'], df[column])[0]:.3f}")
            where = ((0.97, 0.05, "right", "bottom") if column == "Jaccard"
                     else (0.04, 0.96, "left", "top"))
        x, y, ha, va = where
        ax.text(x, y, note, transform=ax.transAxes, ha=ha, va=va,
                fontsize=SMALL, color=ps.INK_SOFT, linespacing=1.4)
    save(fig, name)


def figure_s3(name: str) -> None:
    df = paths.result("2d_pairs_all_cause.csv")
    df = df[df["framework"] == "life table"]
    lambdas = sorted(float(c.split("lambda")[1]) for c in df.columns
                     if c.startswith("W2d_lambda"))
    styles = [("W1", "Age only (one-dimensional)", ps.INK, "-", "o")]
    for lam, colour, style, marker in zip(
            lambdas, ps.SERIES, [DASH, DOT, "-"], ["s", "^", "D"]):
        styles.append((f"W2d_lambda{lam:g}", f"Age and cause, $\\lambda$ = {lam:g}",
                       colour, style, marker))
    fig, axes = canvas(7.4, 1, 2, sharey=True)
    for ax, letter, sex in zip(axes, "ab", ["Women", "Men"]):
        sub = df[df["sex"] == sex].sort_values("year")
        for column, label, colour, style, marker in styles:
            ax.plot(sub["year"], sub[column], color=colour, linestyle=style,
                    marker=marker, markersize=3, label=label)
        ax.set_xticks(sorted(df["year"].unique()))
        ax.set_yticks(np.arange(2.5, 5.1, 0.5))
        ax.set_xlabel("Year")
        panel(ax, letter, sex)
    axes[0].set_ylabel("Distance (years)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center",
               ncol=2)
    save(fig, name)


FIGURES = {"1": figure_1, "2": figure_2, "3": figure_3, "4": figure_4,
           "S1": figure_s1, "S2": figure_s2, "S3": figure_s3}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--only", nargs="+", choices=list(FIGURES))
    args = parser.parse_args()
    apply()
    for key in args.only or FIGURES:
        FIGURES[key](f"figure_{key}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
