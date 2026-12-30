"""Figure D1: W1 against two established dissimilarity measures.

Panel (a) the non-overlap index against W1, with the pure-shift approximation
(1 - J) ~ 2 p(M) W1 / (1 + ...) shown for reference; panel (b) the same
relationship expressed as the approximation error; panel (c) the
Kullback-Leibler divergence against W1.

The point is that both measures rank pairs of populations much as W1 does, while
neither is in years nor reduces to a difference in means.

Run::

    python scripts/figureD1_other_measures.py
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

import paths
import pubstyle as ps

import lifetable as lt
from hmd_download import load_period_lifetables

SAMPLE = 9000


def modal_density() -> pd.DataFrame:
    """The modal density p(M) of each population's d(x), keyed for merging."""
    tables = load_period_lifetables()
    index, _, lx = lt.survivorship_matrix(tables)
    dx = np.array([lt.dx_from_lx(row) for row in lx])
    return (pd.DataFrame({"modal_density": dx.max(axis=1)}, index=index)
            .reset_index()
            .rename(columns={"Country": "Country_A"}))


def build(df, path):
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.9))
    point = df.sample(SAMPLE, random_state=0) if len(df) > SAMPLE else df
    overlap = 1 - point["Jaccard"]

    ax = axes[0]
    ax.scatter(point["W1"], point["Jaccard"], s=7, alpha=0.30, color=ps.BLUE,
               edgecolors="none", rasterized=True)
    r, _ = pearsonr(df["W1"], df["Jaccard"])
    rho, _ = spearmanr(df["W1"], df["Jaccard"])
    ax.text(0.96, 0.06, f"$r$ = {r:.3f}\n$\\rho$ = {rho:.3f}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=10,
            color=ps.INK_SOFT, linespacing=1.5)
    ax.set_xlabel("Wasserstein distance $W_1$ (years)")
    ax.set_ylabel("Non-overlap index $1-J$")
    ps.panel(ax, "a", "Non-overlap index")

    ax = axes[1]
    if "approx_error" in point:
        ax.scatter(point["W1"], point["approx_error"], s=7, alpha=0.30,
                   color=ps.GREEN, edgecolors="none", rasterized=True)
        ax.axhline(0, color=ps.RULE, linewidth=1.1)
        ax.text(0.96, 0.94,
                f"mean {df['approx_error'].mean():+.3f}\n"
                f"mean |error| {df['approx_error'].abs().mean():.3f}",
                transform=ax.transAxes, ha="right", va="top", fontsize=10,
                color=ps.INK_SOFT, linespacing=1.5)
    ax.set_xlabel("Wasserstein distance $W_1$ (years)")
    ax.set_ylabel("Pure-shift approximation error")
    ps.panel(ax, "b", "Where the approximation fails")

    ax = axes[2]
    ax.scatter(point["W1"], point["KL"], s=7, alpha=0.30, color=ps.VERMILLION,
               edgecolors="none", rasterized=True)
    r, _ = pearsonr(df["W1"], df["KL"])
    rho, _ = spearmanr(df["W1"], df["KL"])
    ax.text(0.04, 0.94, f"$r$ = {r:.3f}\n$\\rho$ = {rho:.3f}",
            transform=ax.transAxes, ha="left", va="top", fontsize=10,
            color=ps.INK_SOFT, linespacing=1.5)
    ax.set_xlabel("Wasserstein distance $W_1$ (years)")
    ax.set_ylabel("Kullback--Leibler divergence")
    ps.panel(ax, "c", "KL divergence")

    fig.tight_layout(w_pad=2.2)
    return ps.save(fig, path)


def main() -> int:
    ps.apply()
    paths.rule("FIGURE D1  W1 against the non-overlap index and KL divergence")
    df = paths.result("period_cross_country.csv")
    df = df.merge(modal_density(), on=["Country_A", "Sex", "Year"], how="left")
    # First-order expansion of 1 - J in a pure location shift of size W1.
    tv = (df["modal_density"] * df["W1"]).clip(upper=1.0)
    df["approx_error"] = (2 * tv / (1 + tv)) - df["Jaccard"]

    for label, col in [("non-overlap index", "Jaccard"),
                       ("KL divergence", "KL")]:
        ok = df[[col, "W1"]].dropna()
        r, _ = pearsonr(ok["W1"], ok[col])
        rho, _ = spearmanr(ok["W1"], ok[col])
        print(f"  {label:20s} r = {r:.4f}   rho = {rho:.4f}   n = {len(ok):,}")
    print(f"  pure-shift approximation: mean error "
          f"{df['approx_error'].mean():+.4f}, mean |error| "
          f"{df['approx_error'].abs().mean():.4f}")
    build(df, paths.FIGURES / "figureD1_other_measures.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
