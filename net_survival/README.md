## 1. Install

Python 3.11 or newer.

```bash
pip install -r requirements.txt
```

## 2. Data

**Human Mortality Database.** An account is needed — register at
<https://www.mortality.org>. Put the credentials in a file called `.env` beside
these scripts, that is next to `download_data.py`:

```
MY_USERNAME=you@example.org
MY_PASSWORD=your-password
```

```bash
python download_data.py            # about 260 MB, cached under data/_raw
```


**Cause-of-death data** (Figure 6 only) have no download API and their own
registration. Fetch them by hand:

1. Register and log in at <https://mortality.org/Data/HCD>
2. Download the cause-of-death files for **France** and the **United States**
3. Put the CSV files in `data/`

Everything except Figure 6 reproduces without them; `figure6_causes.py` says so
and exits cleanly if they are absent.

## 3. Compute

```bash
python compute_results.py          # about 20 minutes
```


## 4. Figures and tables

```bash
python make_all_figures.py
```

## 5. Check the numbers

```bash
python check_numbers.py
```

Compares 75 numbers quoted in the manuscript against `results/`, prints one line
per claim, and exits non-zero if any disagree. On a correct replication it ends
with

```
75 claims checked, 0 disagree (tolerance 0.051)
```

## 6. The R replication

`R_version/` holds an independent implementation of the whole analysis in R. It
reads the same `data/` this downloader fills, writes its own `R_version/results`
and `R_version/figures`:

```bash
cd R_version
Rscript compute_results.R          # about 50 seconds
Rscript make_all_figures.R
```

