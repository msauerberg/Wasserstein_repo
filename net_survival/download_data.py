"""Download every input the final manuscript needs from the HMD.

Fetches, for all Human Mortality Database populations:

* period life tables, 1x1 (``ltper_1x1``) -- female, male and total;
* cohort life tables, 1x1 (``ltcoh_1x1``), used by the decomposition;
* death counts, 1x1 (``Deaths_1x1``);
* exposures, 1x1 (``Exposures_1x1``).

Raw files are cached under ``data/_raw`` and the assembled tables written to
``data/``, so a second run costs nothing and the analysis is reproducible
offline.  This is a thin wrapper around ``src/hmd_download.py``: the downloading
logic lives there and is not duplicated here.

Cause-of-death data are NOT downloaded here
-------------------------------------------
The two-dimensional extension (Figure 6) uses cause-of-death counts from the
Human Cause-of-Death Database, which offers no download API and requires its own
registration.  Fetch them by hand:

    1. Register and log in at  https://mortality.org/Data/HCD
    2. Download the cause-of-death files for France and the United States.
    3. Put the CSV files in  data/

``figure6_causes.py`` reports exactly what it looked for if they are absent.

Credentials
-----------
An HMD account is required.  Put it in a ``.env`` file at the repository root::

    MY_USERNAME=you@example.org
    MY_PASSWORD=...

Run::

    python src/final/download_data.py
    python src/final/download_data.py --check          # report what is cached
    python src/final/download_data.py --what period    # one dataset only
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv

import paths

import hmd_download as hmd

HCD_URL = "https://mortality.org/Data/HCD"

# Where a .env may reasonably have been put.  The downloader itself looks only
# beside the scripts, and its complaint does not say so, which is the easiest
# thing in the world to trip over on a fresh machine.  We look in the likely
# places, load whichever we find, and name the ones we tried when we find none.
ENV_LOCATIONS = [
    paths.ROOT / ".env",
    Path.cwd() / ".env",
    paths.LIB / ".env",
    paths.ROOT.parent / ".env",
]


def credentials() -> tuple[str | None, str]:
    """Load the HMD credentials, and say where they came from."""
    tried = []
    for candidate in dict.fromkeys(ENV_LOCATIONS):
        if candidate.is_file():
            load_dotenv(candidate)
            if os.getenv("MY_USERNAME") and os.getenv("MY_PASSWORD"):
                return str(candidate), "ok"
            tried.append(f"{candidate}  (found, but no MY_USERNAME/MY_PASSWORD)")
        else:
            tried.append(str(candidate))
    if os.getenv("MY_USERNAME") and os.getenv("MY_PASSWORD"):
        return "the environment", "ok"
    return None, "\n".join(f"    {t}" for t in tried)


def explain_missing(detail: str) -> None:
    print("An HMD account is needed, and no credentials were found.\n")
    print("  Looked for a .env file here:")
    print(detail)
    print(f"\n  Create {paths.ROOT / '.env'} containing exactly two lines:\n")
    print("    MY_USERNAME=you@example.org")
    print("    MY_PASSWORD=your-password\n")
    print("  Register at https://www.mortality.org if you have no account yet.")
    print("  No quotes, no spaces around the = sign.")


def report() -> int:
    """Say what is available locally, and return 1 if anything essential is not."""
    where, detail = credentials()
    print(f"HMD credentials: {'from ' + where if where else 'NOT FOUND'}\n")

    raw = paths.DATA / "_raw"
    if raw.exists():
        files = sorted(raw.iterdir())
        size = sum(f.stat().st_size for f in files) / 1e6
        print(f"raw cache {raw}: {len(files)} files, {size:,.1f} MB")
    else:
        print(f"raw cache {raw}: empty")

    missing = 0
    for label, loader in [
        ("period life tables", hmd.load_period_lifetables),
        ("cohort life tables", hmd.load_cohort_lifetables),
        ("deaths", hmd.load_deaths),
        ("exposures", hmd.load_exposures),
    ]:
        try:
            df = loader()
        except Exception as exc:                                # noqa: BLE001
            print(f"  {label:20s} MISSING ({type(exc).__name__})")
            missing += 1
            continue
        print(f"  {label:20s} {len(df):>10,} rows, "
              f"{df['Country'].nunique():>2} populations, "
              f"{df['Year'].min()}-{df['Year'].max()}")

    causes = sorted(paths.DATA.glob("*.csv"))
    hcd = [p for p in causes if not p.name.startswith(("hmd_", "period_",
                                                       "cohort_", "deaths",
                                                       "exposures"))]
    print(f"\n  cause-of-death CSVs in {paths.DATA}: {len(hcd)}")
    if not hcd:
        print(f"    none -- download them by hand from {HCD_URL} "
              "(see the module docstring)")
    return 1 if missing else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true",
                        help="only report what is already available locally")
    parser.add_argument("--what", nargs="+",
                        default=["period", "cohort", "deaths", "exposures"],
                        choices=["period", "cohort", "deaths", "exposures"],
                        help="which datasets to fetch (default: all)")
    parser.add_argument("--refresh", action="store_true",
                        help="re-download even if a raw file is cached")
    args = parser.parse_args(argv)

    if args.check:
        return report()

    # Load the credentials before delegating: python-dotenv leaves os.environ
    # populated, so the downloader's own lookup succeeds wherever the file was.
    where, detail = credentials()
    if where is None:
        explain_missing(detail)
        return 1
    print(f"HMD credentials from {where}\n")

    forwarded = ["--what", *args.what] + (["--refresh"] if args.refresh else [])
    status = hmd.main(forwarded)
    if status != 0:
        return status

    paths.rule("What is available now")
    report()
    print(f"\nCause-of-death data must be downloaded manually from {HCD_URL}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
