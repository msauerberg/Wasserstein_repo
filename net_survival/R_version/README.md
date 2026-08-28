# R replication


## 1. Install

R 4.3 or newer, and:

```r
install.packages(c("data.table", "ggplot2", "patchwork", "ragg",
                   "systemfonts", "transport"))
```

## 2. Data

Run the Python downloader first, from the bundle root:

```bash
python download_data.py --check     # confirms the HMD credentials in .env
python download_data.py             # about 260 MB, cached under data/_raw
```

The cause-of-death files for Figure 6 have no download API and must be fetched
by hand from <https://mortality.org/Data/HCD> into `data/`.

## 3. Compute

```bash
cd R_version
Rscript compute_results.R          # about 50 seconds
```

## 4. Figures and tables

```bash
Rscript make_all_figures.R
```
