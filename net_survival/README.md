# The Wasserstein Distance for Mortality Comparisons

Code and manuscript for *The Wasserstein Distance for Mortality Comparisons:
Absolute versus Net Differences in Survival* (Markus Sauerberg).

The paper is [latex/wasserstein_mortality.tex](latex/wasserstein_mortality.tex).
Every number and figure in it comes from the scripts below.

## Reproduce the paper

Requires [uv](https://docs.astral.sh/uv/) and a free account at the
[Human Mortality Database](https://www.mortality.org).

```bash
uv sync                                     # 1. install the Python packages
cp .env.example .env                        # 2. enter your HMD login in .env
uv run python scripts/download_data.py      #    download, about 60 MB compressed
uv run python scripts/compute_results.py    # 3. results/*.csv, about 2 minutes
uv run python scripts/make_all_figures.py   # 4. latex/figures_final/*.png
uv run python scripts/check_numbers.py      # 5. compare the paper with results/
cd latex && latexmk -pdf wasserstein_mortality.tex
```

Step 5 reads the numbers out of the `.tex` file and exits with an error if one of
them does not match the results.

**Cause-of-death data** (Appendix E) have no download API. Get the
files for France and the United States by hand from
<https://mortality.org/Data/HCD> and put them in `data/`:
`FRATNP_d_short_idr.csv`, `FRATNP_e.csv`, `USA_d_short_idr.csv`, `USA_e.csv`.

The HMD is revised regularly. A new download can change the last digits; step 5
shows which numbers are affected.

## Contents

| Path | Contents |
|---|---|
| `src/lifetable.py` | Life tables, crossings, $W_1$, $\Lambda$, $\Psi$ |
| `src/signed_le.py` | Sign-weighted life expectancy: exact decomposition of $W_1$ and $\Delta e_0$ by age and cause; signed life disparity |
| `src/analysis_1d_period.py` | Crossings and the three population models |
| `src/analysis_signed_le.py` | Decompositions of country pairs, by age and by cause of death; signed life disparity |
| `src/analysis_2d.py` | Two-dimensional distance over age and cause of death |
| `src/hmd_download.py` | HMD download and loaders |
| `scripts/` | Entry points and one script per figure |
| `R_version/` | Independent replication in R, see its [README](R_version/README.md) |
| `latex/` | Manuscript, bibliography, figures |
| `VYPR/` | Submission to the Vienna Yearbook of Population Research: anonymised manuscript, supplementary material, cover page. Edited separately from `latex/`; its figures are drawn by `scripts/make_vypr_figures.py`. Compile `manuscript.tex` before `supplementary_material.tex` |
| `data/`, `results/` | Inputs and computed tables, not under version control |

`python src/lifetable.py` and `python src/signed_le.py` run the self-tests.

## Where each result comes from

| In the paper | Computed by | Drawn or printed by |
|---|---|---|
| Figure 1 | `src/lifetable.py` | `figure1_mechanism.py` |
| Table 3 | `src/lifetable.py` | `check_numbers.py --verbose` |
| Tables 1 and 2, Figures 2 and 3 | `src/analysis_1d_period.py` | `figure2_crossing_profile.py`, `figure3_penalty.py` |
| Table 4, Figure 4 | `src/analysis_signed_le.py` | `figure4_signed_le.py` |
| Table 5 | `src/analysis_signed_le.py` | `check_numbers.py --verbose` |
| Table C1, Figure C1 | `src/analysis_1d_period.py` | `figureC1_crossing_share.py` |
| Figure D1 | `src/lifetable.py` | `figureD1_other_measures.py` |
| Figure E1 | `src/analysis_2d.py` | `figureE1_causes.py` |
| Table E1 | `src/analysis_signed_le.py` | |
