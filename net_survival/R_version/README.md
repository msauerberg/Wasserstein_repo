# R replication

An independent implementation of the analysis in R. It reads the data that
`scripts/download_data.py` stored in `../data` and writes only to
`R_version/results` and `R_version/figures`.

R 4.3 or newer, and:

```r
install.packages(c("data.table", "R.utils", "ggplot2", "patchwork", "transport"))
install.packages(c("ragg", "systemfonts"))   # optional, better font rendering
```

```bash
cd R_version
Rscript compute_results.R          # about a minute
Rscript make_all_figures.R         # all seven figures
Rscript compare_with_python.R      # differences from ../results
```

The last script compares every numeric column the two versions share and fails if
a difference exceeds 1e-6. The largest difference is of the order of 1e-13. The
cause-of-death decomposition (Table E1) is computed in Python only.
