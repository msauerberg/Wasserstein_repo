## Shared locations for the R replication.
##
## Mirrors paths.py.  The R version lives in <bundle>/R_version and reads the
## data that download_data.py wrote to <bundle>/data.  Everything it produces
## stays inside R_version/, so the Python results are never touched.

r_root <- function() {
  here <- normalizePath(getwd(), winslash = "/", mustWork = TRUE)
  if (basename(here) == "R_version") return(here)
  stop("run the R scripts with R_version as the working directory")
}

R_ROOT     <- r_root()
BUNDLE     <- normalizePath(file.path(R_ROOT, ".."), winslash = "/", mustWork = TRUE)
DATA       <- file.path(BUNDLE, "data")
PY_RESULTS <- file.path(BUNDLE, "results")
PY_FIGURES <- file.path(BUNDLE, "figures")

RESULTS <- file.path(R_ROOT, "results")
FIGURES <- file.path(R_ROOT, "figures")
COMPARE <- file.path(R_ROOT, "comparison")

for (d in c(RESULTS, FIGURES, COMPARE)) dir.create(d, showWarnings = FALSE)

PERIOD_FILE    <- file.path(DATA, "HMD_period_lifetables.csv.gz")
DEATHS_FILE    <- file.path(DATA, "HMD_deaths.csv.gz")
EXPOSURES_FILE <- file.path(DATA, "HMD_exposures.csv.gz")

rule <- function(text) {
  cat("\n", strrep("=", 74), "\n", text, "\n", strrep("=", 74), "\n", sep = "")
}

## One R result table, with a clear error if the analysis has not run.
result <- function(name) {
  path <- file.path(RESULTS, name)
  if (!file.exists(path))
    stop(sprintf("%s is missing.  Run  Rscript compute_results.R", path))
  data.table::fread(path, showProgress = FALSE)
}

## The matching table from the Python replication, for the comparison step.
py_result <- function(name) {
  path <- file.path(PY_RESULTS, name)
  if (!file.exists(path))
    stop(sprintf("%s is missing.  Run the Python replication first.", path))
  data.table::fread(path, showProgress = FALSE)
}
