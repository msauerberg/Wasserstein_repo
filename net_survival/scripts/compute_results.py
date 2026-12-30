"""Compute every number the paper reports and write it to ``results/``.

==========  ===========================  =========================================
step        module in ``src/``           used for
==========  ===========================  =========================================
period      ``analysis_1d_period``       Tables 1-3 and C1, Figures 2, 3, C1, D1
signed      ``analysis_signed_le``       Tables 4, 5 and E1, Figure 4   
2d          ``analysis_2d``              Figure E1
==========  ===========================  =========================================

The figure scripts and ``check_numbers.py`` read the tables written here and
recompute nothing that is stored in them.

Run::

    python scripts/compute_results.py                 # everything, in parallel
    python scripts/compute_results.py --only signed
    python scripts/compute_results.py --quick         # short window, smoke test
"""

from __future__ import annotations

import argparse
import subprocess
import sys

import paths

STEPS = {
    # name      (module,               accepts --quick)
    "period":  ("analysis_1d_period", True),
    "signed":  ("analysis_signed_le", True),
    "2d":      ("analysis_2d",        False),
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--only", nargs="+", default=list(STEPS), choices=list(STEPS),
                        help="run only these steps")
    parser.add_argument("--quick", action="store_true",
                        help="short year window; overwrites results/ with "
                             "numbers that are NOT those of the paper")
    args = parser.parse_args(argv)

    # The steps are independent of one another, so each runs in its own process.
    running = {}
    for step in args.only:
        module, takes_quick = STEPS[step]
        command = [sys.executable, str(paths.LIB / f"{module}.py")]
        if args.quick and takes_quick:
            command.append("--quick")
        running[step] = subprocess.Popen(command, stdout=subprocess.PIPE,
                                         stderr=subprocess.STDOUT, text=True)
    failed = []
    for step, process in running.items():
        output, _ = process.communicate()
        paths.rule(f"{step}   (src/{STEPS[step][0]}.py)")
        print(output)
        if process.returncode:
            failed.append(step)

    paths.rule("Tables written")
    for csv in sorted(paths.RESULTS.glob("*.csv")):
        print(f"  {csv.relative_to(paths.ROOT)}  ({csv.stat().st_size / 1e6:.1f} MB)")
    if failed:
        print("\nFAILED: " + ", ".join(failed))
        return 1
    print("\nNext:  python scripts/make_all_figures.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
