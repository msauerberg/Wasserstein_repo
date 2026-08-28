"""Compute every number the final manuscript reports.

Runs the three comparisons (cross-country, sex gap, time trend), the three
frameworks (life table, observed population, constant birth), the two
decompositions, and the two-dimensional age-by-cause extension, then writes the
result tables to ``results/``.  The figure scripts read those tables; none of
them recomputes anything, so a figure can never disagree with a table.

The heavy lifting is done by the analysis modules in ``src/``.  This script is
the manifest of what the manuscript needs and the single entry point for
regenerating it.

Run::

    python src/final/compute_results.py                  # everything
    python src/final/compute_results.py --max-age 100    # appendix sensitivity
    python src/final/compute_results.py --skip 2d decomposition
    python src/final/compute_results.py --quick          # fast smoke run
"""

from __future__ import annotations

import argparse

import paths

STEPS = {
    # name           module                     own arguments   accepts --quick
    "period":        ("analysis_1d_period",     [], True),
    "decomposition": ("analysis_decomposition", [], True),
    # analysis_2d covers five country-years and takes seconds, so it has no
    # --quick of its own; forwarding one would make it exit with a usage error.
    "2d":            ("analysis_2d",            [], False),
}

# The tail-floor scan recounts every crossing at five thresholds, five times the
# work of the main count.  The manuscript no longer reports that table, so it is
# off unless asked for.
TAIL_FLOOR_SCAN = "--tail-floor-scan"


def run(name: str, extra: list[str]) -> int:
    """Run one analysis module as if from the command line."""
    module_name, own_args, _ = STEPS[name]
    paths.rule(f"{name}   ({module_name}.py {' '.join(own_args + extra)})")
    module = __import__(module_name)
    status = module.main(own_args + extra)
    if status not in (0, None):
        print(f"  {module_name} exited with {status}")
        return int(status)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--max-age", type=int, default=None,
                        help="close the age range at this age with an "
                             "open-ended group. The manuscript uses the full "
                             "range to 110 throughout, so this is only for "
                             "checking how much the choice matters; nothing in "
                             "the paper depends on it")
    parser.add_argument("--tail-floor-scan", action="store_true",
                        help="also recount crossings at five tail-floor "
                             "thresholds (five times the work; the manuscript "
                             "does not report it)")
    parser.add_argument("--skip", nargs="+", default=[], choices=list(STEPS),
                        help="analyses to leave out")
    parser.add_argument("--only", nargs="+", default=None, choices=list(STEPS),
                        help="run only these analyses")
    parser.add_argument("--quick", action="store_true",
                        help="short year window, for a fast check")
    args = parser.parse_args(argv)

    wanted = [s for s in (args.only or STEPS) if s not in args.skip]

    extra: dict[str, list[str]] = {s: [] for s in STEPS}
    if args.quick:
        for s in extra:
            if STEPS[s][2]:
                extra[s].append("--quick")
    if args.tail_floor_scan:
        extra["period"].append(TAIL_FLOOR_SCAN)
    if args.max_age is not None:
        # Only the period analysis has an age-range option; the sensitivity
        # tables are written to their own directory so the main results survive.
        extra["period"] += ["--max-age", str(args.max_age),
                            "--out-dir", f"max_age_{args.max_age}"]
        if "period" not in wanted:
            print("--max-age only affects the period analysis, which is skipped")

    for step in wanted:
        status = run(step, extra[step])
        if status:
            return status

    paths.rule("Tables written")
    target = (paths.RESULTS if args.max_age is None
              else paths.RESULTS / f"max_age_{args.max_age}")
    for csv in sorted(target.glob("*.csv")):
        print(f"  {csv.relative_to(paths.ROOT)}  ({csv.stat().st_size / 1e6:.1f} MB)")
    print(f"\nNext:  {paths.cmd('make_all_figures.py')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
