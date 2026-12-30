#!/usr/bin/env Rscript
## Compare the tables of the R replication with those of the Python pipeline.
##
##   Rscript compare_with_python.R      # after compute_results.R
##
## Every numeric column that both versions share is compared; the largest
## absolute difference is printed per table, and the script exits non-zero if
## one exceeds the tolerance.

suppressPackageStartupMessages(library(data.table))
source("R/paths.R")
TOL <- 1e-6
TABLES <- list(
  "period_comparison_summary.csv"     = c("comparison", "start_age"),
  "period_framework_summary.csv"      = c("framework", "start_age"),
  "signed_crossing_by_age.csv"        = c("comparison", "age_band", "quantity"),
  "signed_summary.csv"                = "comparison",
  "signed_examples.csv"               = "example",
  "2d_pairs_all_cause.csv"            = c("country_A", "country_B", "year", "sex", "framework"))
bad <- FALSE
for (name in names(TABLES)) {
  key <- TABLES[[name]]
  r <- result(name)
  m <- merge(r, py_result(name), by = key, suffixes = c(".r", ".py"))
  cols <- sub("[.]r$", "", grep("[.]r$", names(m), value = TRUE))
  cols <- cols[vapply(cols, function(v) is.numeric(m[[paste0(v, ".r")]]) &&
                                        is.numeric(m[[paste0(v, ".py")]]), logical(1))]
  d <- vapply(cols, function(v) max(0, abs(m[[paste0(v, ".r")]] - m[[paste0(v, ".py")]]),
                                    na.rm = TRUE), numeric(1))
  ok <- max(d) <= TOL && nrow(m) == nrow(r)
  bad <- bad || !ok
  cat(sprintf("%-36s %4d rows, %2d columns, largest difference %.1e (%s) %s\n", name,
              nrow(m), length(cols), max(d), names(which.max(d)), if (ok) "" else "  <-- CHECK"))
}
quit(status = as.integer(bad))
