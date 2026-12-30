#!/usr/bin/env Rscript
## Build every figure of the manuscript in R and print every number it quotes.
##
## Each figure has its own script; this runs them all in order and writes the
## PNGs to R_version/figures/.  Nothing here computes results -- the figures
## read the tables compute_results.R wrote, so a figure cannot disagree with a
## table.
##
## Run from the R_version directory:
##
##   Rscript make_all_figures.R
##   Rscript make_all_figures.R --only 4 C1

suppressPackageStartupMessages({
  library(data.table)
  library(ggplot2)
  library(patchwork)
})

source("R/paths.R")
source("R/hmd_load.R")
source("R/lifetable.R")
source("R/analysis_period.R")
source("R/pubstyle.R")
source("figure1_mechanism.R")
source("figure2_crossing_profile.R")
source("figure3_penalty.R")
source("figureD1_other_measures.R")
source("R/signed_le.R")
source("figureC1_crossing_share.R")
source("figure4_signed_le.R")
source("figureE1_causes.R")

SCRIPTS <- list("1" = figure1_main, "2" = figure2_main, "3" = figure3_main,
                "4" = figure4_main, "C1" = figureC1_main,
                "D1" = figureD1_main, "E1" = figureE1_main)

args <- commandArgs(trailingOnly = TRUE)
only <- NULL
i <- match("--only", args)
if (!is.na(i)) only <- args[-seq_len(i)]
wanted <- if (is.null(only)) names(SCRIPTS) else intersect(names(SCRIPTS), only)

failed <- character(0)
for (key in wanted) {
  status <- SCRIPTS[[key]]()
  if (!is.null(status) && identical(as.integer(status), 1L))
    failed <- c(failed, key)
}

## Tables 1 and 2: the three comparisons.
if (is.null(only)) {
  rule("TABLES 1 and 2  the three comparisons")
  s <- result("period_comparison_summary.csv")
  show <- c("comparison", "start_age", "n_pairs", "pct_with_crossing",
            "pct_multiple_crossings", "pct_material_crossing",
            "median_first_crossing_age", "mean_gap", "mean_W1",
            "mean_2min_PN", "mean_reversal_share", "mean_advantage_regimes",
            "mean_excess_share_pct", "pearson_r")
  print(s[, ..show], digits = 5)
}

rule("Figures written")
for (png in sort(list.files(FIGURES, pattern = "[.]png$", full.names = TRUE)))
  cat(sprintf("  figures/%s  (%s kB)\n", basename(png),
              format(round(file.size(png) / 1e3), big.mark = ",")))
if (length(failed)) {
  cat("\nnot built: ", paste(failed, collapse = ", "), "\n", sep = "")
  quit(status = 1)
}
cat("\nNext:  Rscript compare_with_python.R\n")
