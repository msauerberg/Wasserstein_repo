"""Download the Human Mortality Database inputs and load them back.

This module owns everything that knows about HMD file formats and about where
the data lives on disk.  The analysis scripts only call the ``load_*``
functions.

An HMD account is required.  Put the credentials in a ``.env`` file at the
repository root::

    MY_USERNAME=you@example.org
    MY_PASSWORD=...

Command line
------------
::

    python src/hmd_download.py                     # everything, all countries
    python src/hmd_download.py --what period       # period life tables only
    python src/hmd_download.py --countries SWE FRATNP USA
    python src/hmd_download.py --refresh           # ignore the raw cache

Four datasets are produced in ``data/``:

``HMD_period_lifetables.csv.gz``
    ``?ltper_1x1`` for women, men and both sexes -- the basis of the
    period version of the one-dimensional analysis.
``HMD_cohort_lifetables.csv.gz``
    ``?ltcoh_1x1``, available for a minority of countries -- the cohort
    version.
``HMD_deaths.csv.gz`` and ``HMD_exposures.csv.gz``
    ``Deaths_1x1`` and ``Exposures_1x1``.  The observed death counts are the
    ``N(x) * m(x)`` used by the population-based version of the crossover
    analysis, as opposed to the life-table deaths ``l(x) * m(x)``.

The cause-of-death inputs of the two-dimensional analysis come from a
*different* source (the Human Cause-of-Death Database, causesofdeath.org) and
are not downloadable with HMD credentials; see :func:`check_cause_of_death_data`.
"""

from __future__ import annotations

import argparse
import io
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "_raw"

BASE_URL = "https://www.mortality.org/File/GetDocument/hmd.v6/"
LOGIN_URL = "https://www.mortality.org/Account/Login"
AVAILABILITY_URL = "https://mortality.org/Data/DataAvailability"

PERIOD_FILE = DATA_DIR / "HMD_period_lifetables.csv.gz"
COHORT_FILE = DATA_DIR / "HMD_cohort_lifetables.csv.gz"
DEATHS_FILE = DATA_DIR / "HMD_deaths.csv.gz"
EXPOSURES_FILE = DATA_DIR / "HMD_exposures.csv.gz"

# HMD splits every count file into Female / Male / Total columns; the life
# tables come as three separate files.  Both are mapped onto these labels.
SEX_LABELS = {"Female": "Women", "Male": "Men", "Total": "Both"}

LIFETABLE_FILES = {
    "period": {"Women": "fltper_1x1", "Men": "mltper_1x1", "Both": "bltper_1x1"},
    "cohort": {"Women": "fltcoh_1x1", "Men": "mltcoh_1x1", "Both": "bltcoh_1x1"},
}

# Countries for which HMD publishes cohort life tables.  Used as the default so
# that a full run does not generate ~40 pointless 404s.
COHORT_COUNTRIES = [
    "DNK", "FIN", "FRATNP", "ISL", "ITA", "NLD", "NOR", "ESP", "SWE", "CHE",
    "GBRTENW", "GBR_SCO",
]

# HMD ships several nested or overlapping populations.  Keeping all of them
# fills a pairwise analysis with near-duplicates (Germany against West Germany,
# England & Wales against the whole UK), and near-duplicate survivorship curves
# cross constantly for purely numerical reasons -- which badly distorts any
# statistic about how often they cross.
REDUNDANT_POPULATIONS = [
    "FRACNP",             # civilian France; FRATNP (total) is kept
    "DEUTE", "DEUTW",     # East and West Germany; DEUTNP is kept
    "GBRCENW", "GBR_NP",  # civilian E&W and the whole UK; GBRTENW is kept
    "NZL_MA", "NZL_NM",   # Maori / non-Maori New Zealand; NZL_NP is kept
]


# --------------------------------------------------------------------------
# Downloading
# --------------------------------------------------------------------------

def get_country_codes() -> list[str]:
    """Scrape the HMD data-availability page for the list of country codes."""
    page = urllib.request.urlopen(AVAILABILITY_URL)
    soup = BeautifulSoup(page, "html.parser")
    codes = []
    for link in soup.find_all("a", attrs={"href": re.compile("=")}):
        codes.append(link.get("href").split("=")[1].strip())
    # Preserve order but drop duplicates.
    return list(dict.fromkeys(c for c in codes if c))


class HMDClient:
    """A logged-in HMD session with an on-disk cache of the raw text files."""

    def __init__(self, username: str, password: str, refresh: bool = False,
                 pause: float = 0.2):
        self.session = requests.Session()
        self.refresh = refresh
        self.pause = pause
        self._login(username, password)

    def _login(self, username: str, password: str) -> None:
        res = self.session.get(LOGIN_URL)
        soup = BeautifulSoup(res.content, "html.parser")
        token = soup.find("input", {"name": "__RequestVerificationToken"})["value"]
        payload = {
            "ReturnUrl": "https://www.mortality.org/Home/Index",
            "Email": str(username),
            "Password": str(password),
            "__RequestVerificationToken": token,
        }
        response = self.session.post(LOGIN_URL, data=payload)
        if response.status_code != 200:
            raise RuntimeError(f"HMD login failed with status {response.status_code}")

    def fetch(self, country_code: str, stem: str) -> str | None:
        """Return the raw text of ``<country>/STATS/<stem>.txt``, or ``None``.

        ``None`` means the file does not exist for that country, which is the
        normal case for cohort life tables.
        """
        cached = RAW_DIR / f"{country_code}_{stem}.txt"
        if cached.exists() and not self.refresh:
            return cached.read_text(encoding="utf-8", errors="replace")

        url = f"{BASE_URL}{country_code}/STATS/{stem}.txt"
        response = self.session.get(url, allow_redirects=False)
        time.sleep(self.pause)
        if response.status_code != 200:
            return None
        text = response.content.decode("utf-8", errors="replace")
        # A login redirect or an error page comes back as HTML, not as a table.
        if text.lstrip().startswith("<"):
            return None
        cached.parent.mkdir(parents=True, exist_ok=True)
        cached.write_text(text, encoding="utf-8")
        return text


def _read_hmd_table(text: str) -> pd.DataFrame:
    """Parse an HMD fixed-width text file (two header lines, then a table)."""
    return pd.read_csv(io.StringIO(text), sep=r"\s+", skiprows=2)


def download_lifetables(client: HMDClient, codes: list[str], kind: str) -> pd.DataFrame:
    """Download ``period`` or ``cohort`` life tables for the given countries."""
    frames = []
    missing = []
    for code in codes:
        got_any = False
        for sex, stem in LIFETABLE_FILES[kind].items():
            text = client.fetch(code, stem)
            if text is None:
                continue
            df = _read_hmd_table(text)
            df.insert(0, "Country", code)
            df.insert(1, "Sex", sex)
            frames.append(df)
            got_any = True
        if got_any:
            print(f"  {code}: {kind} life tables")
        else:
            missing.append(code)
    if missing:
        print(f"  no {kind} life tables for: {', '.join(missing)}")
    if not frames:
        raise RuntimeError(f"no {kind} life tables could be downloaded")
    return pd.concat(frames, ignore_index=True)


def download_counts(client: HMDClient, codes: list[str], stem: str,
                    value_name: str) -> pd.DataFrame:
    """Download a Female/Male/Total count file and return it in long form."""
    frames = []
    missing = []
    for code in codes:
        text = client.fetch(code, stem)
        if text is None:
            missing.append(code)
            continue
        df = _read_hmd_table(text)
        df = df.melt(
            id_vars=["Year", "Age"],
            value_vars=[c for c in ("Female", "Male", "Total") if c in df.columns],
            var_name="Sex",
            value_name=value_name,
        )
        df["Sex"] = df["Sex"].map(SEX_LABELS)
        df.insert(0, "Country", code)
        frames.append(df)
        print(f"  {code}: {stem}")
    if missing:
        print(f"  no {stem} for: {', '.join(missing)}")
    if not frames:
        raise RuntimeError(f"no {stem} files could be downloaded")
    return pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------

def _clean_lifetable(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce types, resolve ``110+`` and drop rows without a usable ``qx``."""
    df = df.copy()
    df["Age"] = (
        df["Age"].astype(str).str.strip().str.rstrip("+").astype(int)
    )
    df["Year"] = pd.to_numeric(df["Year"], errors="coerce").astype("Int64")
    for col in ("mx", "qx", "ax", "lx", "dx", "Lx", "Tx", "ex"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Year", "qx"])
    df["Year"] = df["Year"].astype(int)
    return df.sort_values(["Country", "Sex", "Year", "Age"], ignore_index=True)


def _drop_incomplete_series(df: pd.DataFrame, age_col: str = "Age") -> pd.DataFrame:
    """Keep only country/sex/year series that cover the full age range.

    The notebooks dropped whole *years* whenever any country had a gap, which
    also discards perfectly good series.  Dropping the incomplete series
    instead keeps far more data and never mixes a truncated life table into a
    comparison.
    """
    expected = df.groupby(["Country", "Sex", "Year"])[age_col].transform("size")
    full = expected.max()
    return df[expected == full].reset_index(drop=True)


def load_period_lifetables(path: Path = PERIOD_FILE,
                           drop_incomplete: bool = True) -> pd.DataFrame:
    """Period life tables: ``Country, Sex, Year, Age, mx, qx, ..., ex``."""
    df = _clean_lifetable(_require(path))
    return _drop_incomplete_series(df) if drop_incomplete else df


def load_cohort_lifetables(path: Path = COHORT_FILE, close_at: int | None = 100,
                           drop_incomplete: bool = True) -> pd.DataFrame:
    """Cohort life tables.

    Cohort tables are only complete for cohorts that have (nearly) died out, so
    the recent ages of recent cohorts are extinct-cohort estimates or missing.
    With ``close_at`` set, the table is closed at that age by forcing
    ``qx = 1``, which is what the original notebook did at age 100.
    """
    df = _clean_lifetable(_require(path))
    if close_at is not None:
        df = df[df["Age"] <= close_at].copy()
        df.loc[df["Age"] == close_at, "qx"] = 1.0
    return _drop_incomplete_series(df) if drop_incomplete else df


def load_deaths(path: Path = DEATHS_FILE) -> pd.DataFrame:
    """Observed death counts ``N(x) * m(x)``: ``Country, Sex, Year, Age, Deaths``."""
    return _clean_counts(_require(path), "Deaths")


def load_exposures(path: Path = EXPOSURES_FILE) -> pd.DataFrame:
    """Person-years of exposure ``N(x)``: ``Country, Sex, Year, Age, Exposure``."""
    return _clean_counts(_require(path), "Exposure")


def _clean_counts(df: pd.DataFrame, value_name: str) -> pd.DataFrame:
    df = df.copy()
    df["Age"] = df["Age"].astype(str).str.strip().str.rstrip("+").astype(int)
    df["Year"] = pd.to_numeric(df["Year"], errors="coerce").astype("Int64")
    df[value_name] = pd.to_numeric(df[value_name], errors="coerce")
    df = df.dropna(subset=["Year", value_name])
    df["Year"] = df["Year"].astype(int)
    return df.sort_values(["Country", "Sex", "Year", "Age"], ignore_index=True)


def _require(path: Path) -> pd.DataFrame:
    if not path.exists():
        # Named without a directory prefix: this module is also shipped inside
        # the standalone bundle, where the downloader sits beside it.
        raise FileNotFoundError(
            f"{path} is missing. Download it first with hmd_download.py "
            f"(or download_data.py in the standalone bundle)."
        )
    return pd.read_csv(path, low_memory=False)


# --------------------------------------------------------------------------
# Cause-of-death inputs for the two-dimensional analysis
# --------------------------------------------------------------------------

CAUSE_OF_DEATH_FILES = {
    "FRATNP_deaths": "FRATNP_d_short_idr.csv",
    "FRATNP_exposures": "FRATNP_e.csv",
    "USA_deaths": "USA_d_short_idr.csv",
    "USA_exposures": "USA_e.csv",
}


def check_cause_of_death_data(data_dir: Path = DATA_DIR) -> bool:
    """Report whether the two-dimensional analysis has its inputs."""
    missing = [f for f in CAUSE_OF_DEATH_FILES.values() if not (data_dir / f).exists()]
    if not missing:
        print("Cause-of-death inputs present.")
        return True
    print("Missing cause-of-death inputs for the 2D analysis:")
    for name in missing:
        print(f"  data/{name}")
    print(
        "\nThese come from the Human Cause-of-Death Database "
        "(https://www.causesofdeath.org), which needs its own account and is\n"
        "not served by the HMD endpoints used here. Download the short cause "
        "list ('d_short_idr') and the exposures ('e') per country and drop the\n"
        "CSV files into data/."
    )
    return False


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--what",
        nargs="+",
        default=["period", "cohort", "deaths", "exposures"],
        choices=["period", "cohort", "deaths", "exposures"],
        help="which datasets to download (default: all)",
    )
    parser.add_argument(
        "--countries",
        nargs="+",
        default=None,
        help="HMD country codes (default: every code on the availability page)",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="re-download even if a raw file is already cached in data/_raw",
    )
    args = parser.parse_args(argv)

    load_dotenv(ROOT / ".env")
    username = os.getenv("MY_USERNAME")
    password = os.getenv("MY_PASSWORD")
    if not username or not password:
        print("Set MY_USERNAME and MY_PASSWORD in .env first.", file=sys.stderr)
        return 1

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if args.countries:
        codes = args.countries
    else:
        print("Fetching the list of HMD countries ...")
        codes = get_country_codes()
        print(f"  {len(codes)} countries")

    client = HMDClient(username, password, refresh=args.refresh)

    if "period" in args.what:
        print("\nPeriod life tables")
        df = download_lifetables(client, codes, "period")
        df.to_csv(PERIOD_FILE, index=False)
        print(f"  -> {PERIOD_FILE}  ({len(df):,} rows)")

    if "cohort" in args.what:
        print("\nCohort life tables")
        cohort_codes = args.countries or COHORT_COUNTRIES
        df = download_lifetables(client, cohort_codes, "cohort")
        df.to_csv(COHORT_FILE, index=False)
        print(f"  -> {COHORT_FILE}  ({len(df):,} rows)")

    if "deaths" in args.what:
        print("\nDeath counts")
        df = download_counts(client, codes, "Deaths_1x1", "Deaths")
        df.to_csv(DEATHS_FILE, index=False)
        print(f"  -> {DEATHS_FILE}  ({len(df):,} rows)")

    if "exposures" in args.what:
        print("\nExposures")
        df = download_counts(client, codes, "Exposures_1x1", "Exposure")
        df.to_csv(EXPOSURES_FILE, index=False)
        print(f"  -> {EXPOSURES_FILE}  ({len(df):,} rows)")

    print()
    check_cause_of_death_data()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
