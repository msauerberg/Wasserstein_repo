# The Wasserstein distance for mortality comparisons

Code for the paper *The Wasserstein distance for mortality comparisons:
Absolute versus net differences in survival* by Markus Sauerberg. A preprint is
available at <https://arxiv.org/abs/2608.27120>.

The code calculates the Wasserstein distance between age-at-death distributions,
compares it with the gap in life expectancy at birth, and decomposes both by age
and cause of death.

## How to run the code

You need Python 3.14 or newer, [uv](https://docs.astral.sh/uv/) and a free
account at the [Human Mortality Database](https://www.mortality.org) (HMD).
Run all commands in this folder.

```bash
uv sync                                     # 1. install the Python packages
cp .env.example .env                        # 2. then enter your HMD login in .env
uv run python scripts/download_data.py      # 3. download the HMD data to data/
uv run python scripts/compute_results.py    # 4. calculate all results, about 2 minutes
uv run python scripts/make_vypr_figures.py  # 5. draw the figures of the paper
```

The results are saved as CSV files in `results/`, the figures as EPS and PDF files
in `VYPR/figures/`.

`scripts/make_all_figures.py` draws a second version of the figures as PNG files in
`latex/figures_final/`. The data are the same, but Figure 4 has an older layout.

**Cause-of-death data.** The data for France and the United States cannot be
downloaded by the script. Please download them from
<https://www.mortality.org/Data/HCD> and save them in `data/` as
`FRATNP_d_short_idr.csv`, `FRATNP_e.csv`, `USA_d_short_idr.csv` and `USA_e.csv`.

**Data are not included.** The HMD does not allow its data to be redistributed. It
is also revised regularly, so a new download can lead to small differences from the
numbers in the paper.

## Where to find the results of the paper

| In the paper | File in `results/` | Figure script |
|---|---|---|
| Figure 1 | calculated in the figure script | `figure1_mechanism.py` |
| Tables 1 and 2 | `period_comparison_summary.csv` | |
| Figures 2 and 3 | `period_cross_country.csv` | `figure2_crossing_profile.py`, `figure3_penalty.py` |
| Tables 3, 4 and 5 | `signed_examples.csv` | |
| Figure 4 | `signed_examples_by_age.csv`, `signed_crossing_by_age.csv` | `figure4_signed_le.py` |
| Table S.1, Figure S.1 | `period_framework_summary.csv` and the other `period_*.csv` files | `figureC1_crossing_share.py` |
| Figure S.2 | `period_cross_country.csv` | `figureD1_other_measures.py` |
| Figure S.3 | `2d_*.csv` | `figureE1_causes.py` |
| Table S.2 | `signed_causes.csv` | |

The figure scripts in the last column draw the PNG version.
`make_vypr_figures.py` contains the version used in the paper. The masses of the
advantage regimes and the measures $\Lambda$ and $\Psi$ in Table 3 are calculated
with `compare_pair()` and `advantage_segments()` in `src/lifetable.py`.

## Folders

| Path | Contents |
|---|---|
| `src/lifetable.py` | Life tables, crossings, $W_1$, $\Lambda$, $\Psi$, outsurvival statistic |
| `src/signed_le.py` | Sign-weighted life expectancy, decomposition by age and cause of death, signed life disparity |
| `src/analysis_1d_period.py` | Crossings and the three population models |
| `src/analysis_signed_le.py` | Decomposition of all country pairs |
| `src/analysis_2d.py` | Two-dimensional distance over age and cause of death |
| `src/hmd_download.py` | Download and reading of the HMD data |
| `scripts/` | Scripts to run the analysis and draw the figures |
| `R_version/` | Replication in R, see its [README](R_version/README.md) |

To test the functions, run `uv run python src/lifetable.py` and
`uv run python src/signed_le.py`.
