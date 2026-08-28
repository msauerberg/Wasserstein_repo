"""Check every number the manuscript quotes against the computed tables.

Each claim below is written as (where it appears, what the text says, what the
data say).  The script recomputes the right-hand side from ``results/`` and
prints a line per claim, flagging any that disagree, so the text can be proof-read
against the analysis rather than against an earlier draft.

Run::

    python src/final/check_numbers.py
    python src/final/check_numbers.py --tol 0.05
"""

from __future__ import annotations

import argparse

import numpy as np
from scipy.stats import pearsonr, spearmanr

import paths

import lifetable as lt
from hmd_download import load_period_lifetables


class Checker:
    def __init__(self, tol: float):
        self.tol = tol
        self.rows: list[tuple[str, str, str, float | None, float | None, bool]] = []

    def claim(self, section: str, what: str, said, computed, tol=None):
        """Record one claim.  ``said`` may be None for facts printed for reference."""
        ok = True
        if said is not None and computed is not None:
            limit = self.tol if tol is None else tol
            ok = abs(float(said) - float(computed)) <= limit
        self.rows.append((section, what, said, computed, ok))

    def report(self) -> int:
        bad = [r for r in self.rows if not r[4]]
        width = max(len(r[1]) for r in self.rows)
        current = None
        for section, what, said, computed, ok in self.rows:
            if section != current:
                print(f"\n--- {section}")
                current = section
            mark = "   " if ok else ">> "
            said_s = "-" if said is None else f"{said:g}"
            comp_s = "-" if computed is None else f"{computed:,.4f}".rstrip("0").rstrip(".")
            print(f"{mark}{what:<{width}}  text {said_s:>10}   data {comp_s:>10}")
        print(f"\n{len(self.rows)} claims checked, {len(bad)} disagree "
              f"(tolerance {self.tol})")
        for _, what, said, computed, _ in bad:
            print(f"  MISMATCH  {what}: text says {said:g}, data give {computed:,.4f}")
        return 1 if bad else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--tol", type=float, default=0.051,
                        help="how far a quoted number may sit from the computed "
                             "one before it is flagged (default 0.051, i.e. one "
                             "unit in the last place of a one-decimal figure)")
    args = parser.parse_args(argv)
    c = Checker(args.tol)

    summary = paths.result("period_comparison_summary.csv")
    frameworks = paths.result("period_framework_summary.csv")
    life = paths.result("period_cross_country.csv")
    popn = paths.result("period_cross_country_population.csv")
    within = paths.result("decomposition_within_country.csv")

    def s(comparison, start, col):
        row = summary[(summary.comparison == comparison)
                      & (summary.start_age == start)]
        return float(row[col].iloc[0])

    def f(framework, start, col):
        row = frameworks[(frameworks.framework == framework)
                         & (frameworks.start_age == start)]
        return float(row[col].iloc[0])

    # ---- Results: how often do curves cross -----------------------------
    sec = "Results: crossing frequency"
    c.claim(sec, "cross-country n", 69188, s("cross-country", 0, "n_pairs"))
    c.claim(sec, "cross-country >=1 crossing (%)", 59.8,
            s("cross-country", 0, "pct_with_crossing"))
    c.claim(sec, "cross-country >1 crossing (%)", 27.4,
            s("cross-country", 0, "pct_multiple_crossings"))
    c.claim(sec, "cross-country max crossings", 20,
            s("cross-country", 0, "max_n_crossings"))
    c.claim(sec, "one population dominates (%)", 40,
            100 - s("cross-country", 0, "pct_with_crossing"), tol=0.3)
    c.claim(sec, "time trend n", 4136, s("time trend", 0, "n_pairs"))
    c.claim(sec, "time trend >=1 (%)", 27.8, s("time trend", 0, "pct_with_crossing"))
    c.claim(sec, "time trend >1 (%)", 8.7,
            s("time trend", 0, "pct_multiple_crossings"))
    c.claim(sec, "same population n", 82,
            s("time trend (same population)", 0, "n_pairs"))
    c.claim(sec, "same population >=1 (%)", 7.3,
            s("time trend (same population)", 0, "pct_with_crossing"))
    c.claim(sec, "same population median first age", 105,
            s("time trend (same population)", 0, "median_first_crossing_age"))
    c.claim(sec, "same population mean 2min(P,N)", 0.0001,
            s("time trend (same population)", 0, "mean_2min_PN"), tol=0.0001)
    c.claim(sec, "sex gap n", 1479, s("sex gap", 0, "n_pairs"))
    c.claim(sec, "sex gap >=1 (%)", 10.2, s("sex gap", 0, "pct_with_crossing"))
    c.claim(sec, "sex gap mean 2min(P,N)", 0.001,
            s("sex gap", 0, "mean_2min_PN"), tol=0.0006)

    sec = "Results: no mortality below 30"
    c.claim(sec, "cross-country >=1 (%)", 58.9,
            s("cross-country", 30, "pct_with_crossing"))
    c.claim(sec, "cross-country mean 2min(P,N)", 0.080,
            s("cross-country", 30, "mean_2min_PN"), tol=0.001)
    c.claim(sec, "sex gap >=1 (%)", 4.3, s("sex gap", 30, "pct_with_crossing"))
    c.claim(sec, "sex gap median first age", 103,
            s("sex gap", 30, "median_first_crossing_age"))

    # ---- Results: what crossings cost -----------------------------------
    sec = "Results: what crossings cost"
    penalty = 2 * life["min_PN"]
    c.claim(sec, "mean 2min(P,N)", 0.118, penalty.mean(), tol=0.001)
    c.claim(sec, "mean W1", 3.69, life["W1"].mean(), tol=0.006)
    # The paper's "about 11% of the distance" is the mean of the per-pair
    # ratios.  The ratio of the means is a different number, 3.2%, printed here
    # for reference so the sentence cannot be misread as claiming that.
    c.claim(sec, "share of the distance (%) [mean of ratios]", 11,
            100 * life["reversal_share"].mean(), tol=0.3)
    c.claim(sec, "  same, as ratio of the means (not the paper's figure)", None,
            100 * penalty.mean() / life["W1"].mean())
    edges = life["ex_diff"].quantile([0, .25, .75, 1.0])
    lo = life[life["ex_diff"] <= edges.iloc[1]]
    hi = life[life["ex_diff"] >= edges.iloc[2]]
    c.claim(sec, "bottom-quartile Lambda (%)", 37, 100 * lo["reversal_share"].mean(),
            tol=0.5)
    c.claim(sec, "bottom-quartile cut (years)", 1.1, edges.iloc[1], tol=0.05)
    c.claim(sec, "top-quartile Lambda (%)", 0.11, 100 * hi["reversal_share"].mean(),
            tol=0.01)

    # ---- Results: other measures ----------------------------------------
    sec = "Results: non-overlap and KL"
    c.claim(sec, "non-overlap Pearson r", 0.958,
            pearsonr(life["W1"], life["Jaccard"])[0], tol=0.001)
    c.claim(sec, "non-overlap Spearman rho", 0.958,
            spearmanr(life["W1"], life["Jaccard"])[0], tol=0.001)
    c.claim(sec, "KL Pearson r", 0.936, pearsonr(life["W1"], life["KL"])[0],
            tol=0.001)
    c.claim(sec, "KL Spearman rho", 0.912, spearmanr(life["W1"], life["KL"])[0],
            tol=0.001)

    # ---- Results: decomposition -----------------------------------------
    sec = "Results: decomposition over time"
    for period, shift, location in [("1960-1980", 46.5, 33.5),
                                    ("1980-2000", 69.6, 63.6),
                                    ("2000-2019", 79.7, 85.6)]:
        sub = within[within["Period"] == period]
        c.claim(sec, f"{period} shift share (%)", shift,
                100 * sub["shift_share"].mean(), tol=0.06)
        c.claim(sec, f"{period} location share (%)", location,
                100 * sub["location_share"].mean(), tol=0.06)

    # ---- Appendix: frameworks -------------------------------------------
    sec = "Appendix: frameworks"
    c.claim(sec, "population >=1 (%)", 78.4, f("population", 0, "pct_with_crossing"))
    c.claim(sec, "population >1 (%)", 43.5,
            f("population", 0, "pct_multiple_crossings"))
    c.claim(sec, "population mean 2min(P,N)", 0.298,
            f("population", 0, "mean_2min_PN"), tol=0.001)
    c.claim(sec, "life table median first age", 45,
            f("life table", 0, "median_first_crossing_age"))
    c.claim(sec, "population median first age", 59,
            f("population", 0, "median_first_crossing_age"))
    c.claim(sec, "life table r", 0.998, f("life table", 0, "pearson_r"), tol=0.001)
    c.claim(sec, "population r", 0.990, f("population", 0, "pearson_r"), tol=0.001)
    c.claim(sec, "life table off by >1y (%)", 1.5,
            f("life table", 0, "pct_gap_off_by_over_1y"), tol=0.06)
    c.claim(sec, "population off by >1y (%)", 9.2,
            f("population", 0, "pct_gap_off_by_over_1y"), tol=0.06)
    c.claim(sec, "constant birth >=1 (%)", 70.7,
            f("constant birth", 0, "pct_with_crossing"))
    c.claim(sec, "constant birth mean 2min(P,N)", 0.170,
            f("constant birth", 0, "mean_2min_PN"), tol=0.001)
    c.claim(sec, "constant birth off by >1y (%)", 1.7,
            f("constant birth", 0, "pct_gap_off_by_over_1y"), tol=0.06)
    c.claim(sec, "MADstd r", 0.980, f("constant birth", 0, "pearson_r"), tol=0.001)
    c.claim(sec, "S(CAL) >=1 (%)", 91.1,
            f("constant birth (S, CAL)", 0, "pct_with_crossing"))
    c.claim(sec, "S(CAL) >1 (%)", 83.6,
            f("constant birth (S, CAL)", 0, "pct_multiple_crossings"))
    c.claim(sec, "S(CAL) median first age", 11,
            f("constant birth (S, CAL)", 0, "median_first_crossing_age"))
    c.claim(sec, "30+: life / constant birth / population (%)", None, None)
    for name, said in [("life table", 58.9), ("constant birth", 63.0),
                       ("population", 74.6)]:
        c.claim(sec, f"  30+ {name} >=1 (%)", said,
                f(name, 30, "pct_with_crossing"))

    # ---- Appendix: the yearly correlation trend -------------------------
    sec = "Appendix: correlation over time"
    for label, frame, first, last in [("life table", life, 0.9939, 0.9947),
                                      ("population", popn, 0.9932, 0.9717)]:
        by_year = (frame.groupby("Year")[["ex_diff", "W1"]]
                        .apply(lambda g: pearsonr(g["ex_diff"], g["W1"])[0]))
        c.claim(sec, f"{label} r in 1990", first, by_year.iloc[0], tol=0.0001)
        c.claim(sec, f"{label} r in 2020", last, by_year.iloc[-1], tol=0.0001)

    # ---- Results: the two examples --------------------------------------
    sec = "Results: the two examples of Figure 1"
    tables = load_period_lifetables()
    index, ages, lx = lt.survivorship_matrix(tables)
    for label, ka, kb, said in [
        ("Japan vs USA W1", ("JPN", "Women", 2019), ("USA", "Women", 2019),
         {"W1": 5.84, "gap": 5.84}),
        ("E&W vs Iceland", ("GBRCENW", "Both", 1849), ("ISL", "Both", 1849),
         {"gap": 0.02, "W1": 6.20, "two_min": 6.18, "Lambda": 0.997, "Psi": 2.00}),
    ]:
        r = lt.compare_survival(ages, lx[index.get_loc(ka)],
                                lx[index.get_loc(kb)])
        got = {"gap": abs(r["ex_diff"]), "W1": r["W1"],
               "two_min": 2 * r["min_PN"], "Lambda": r["reversal_share"],
               "Psi": r["advantage_regimes"]}
        for key, value in said.items():
            c.claim(sec, f"{label} {key}", value, got[key],
                    tol=0.006 if key != "Psi" else 0.006)

    # ---- Results: age and cause of death --------------------------------
    sec = "Results: age and cause of death"
    try:
        two_d = paths.result("2d_pairs_all_cause.csv")
        two_d = two_d[two_d["framework"] == "life table"]
        top = max(float(col.split("lambda")[1]) for col in two_d.columns
                  if col.startswith("W2d_lambda"))
        means = {}
        for sex in ("Women", "Men"):
            sub = two_d[two_d["sex"] == sex]
            one, two = sub["W1"].mean(), sub[f"W2d_lambda{top:g}"].mean()
            means[sex] = (one, two)
            c.claim(sec, f"{sex} mean 1D distance (years)", None, one)
            c.claim(sec, f"{sex} mean 2D distance, lambda={top:g}", None, two)
        # The text says both distances are larger for women, and that adding the
        # cause dimension raises the men's distance proportionally more, by 28%
        # against 13%.  Encoded so a replication would catch it if it flipped.
        c.claim(sec, "women's 1D exceeds men's (1 = yes)", 1,
                float(means["Women"][0] > means["Men"][0]), tol=0)
        c.claim(sec, "women's 2D exceeds men's (1 = yes)", 1,
                float(means["Women"][1] > means["Men"][1]), tol=0)
        for sex, said in [("Women", 13), ("Men", 28)]:
            one, two = means[sex]
            c.claim(sec, f"{sex} 2D increment (%)", said,
                    100 * (two / one - 1), tol=0.5)
    except SystemExit:
        print("  2d results missing; skipped")

    paths.rule("Every number the manuscript quotes, against the data")
    return c.report()


if __name__ == "__main__":
    raise SystemExit(main())
