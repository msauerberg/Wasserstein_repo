#!/usr/bin/env Rscript
## Compute every number the paper reports, in R.
##
## Runs the three comparisons (cross-country, sex gap, time trend), the three
## frameworks (life table, observed population, constant birth), the sign-weighted
## life expectancy decomposition, and the two-dimensional age-by-cause extension, then writes
## the result tables to R_version/results/.  The figure scripts read those
## tables; none of them recomputes anything, so a figure can never disagree
## with a table.
##
## The data are the ones scripts/download_data.py cached under ../data, so the R and
## the Python replication read byte-identical inputs.
##
## Run from the R_version directory:
##
##   Rscript compute_results.R                 # everything, about a minute
##   Rscript compute_results.R --skip 2d
##   Rscript compute_results.R --only period

suppressPackageStartupMessages({
  library(data.table)
})

source("R/paths.R")
source("R/hmd_load.R")
source("R/lifetable.R")
source("R/analysis_period.R")
source("R/signed_le.R")
source("R/analysis_2d.R")

args <- commandArgs(trailingOnly = TRUE)
opt_values <- function(flag) {
  i <- match(flag, args)
  if (is.na(i)) return(NULL)
  rest <- args[-seq_len(i)]
  taken <- rest[cumsum(startsWith(rest, "--")) == 0]
  taken
}
STEPS <- c("period", "signed", "2d")
only <- opt_values("--only")
skip <- opt_values("--skip")
wanted <- if (is.null(only)) STEPS else intersect(STEPS, only)
wanted <- setdiff(wanted, skip)

YEARS       <- c(1990, 2020)
TREND_YEARS <- c(1990, 2019)
CAL_MAX_AGE <- 100


# ==========================================================================
# 1  The period analysis
# ==========================================================================

run_period <- function() {
  rule("period   (analysis_period.R)")
  year_from <- YEARS[1]; year_to <- YEARS[2]
  trend_a <- TREND_YEARS[1]; trend_b <- TREND_YEARS[2]
  window <- paste0(year_from, "-", year_to)

  cat("Loading period life tables ...\n")
  lifetables <- load_period_lifetables()
  lifetables <- lifetables[Sex %in% c("Women", "Men")]
  cat(sprintf("  %s rows, %d populations, years %d-%d\n",
              format(nrow(lifetables), big.mark = ","),
              length(unique(lifetables$Country)),
              min(lifetables$Year), max(lifetables$Year)))

  window_tables <- lifetables[Year >= year_from & Year <= year_to]
  sm <- survivorship_matrix(window_tables)
  index <- sm$index; ages <- sm$ages; lx <- sm$lx
  cat(sprintf("  %s life tables in %s on ages %d-%d+\n",
              format(nrow(index), big.mark = ","), window,
              min(ages), max(ages)))
  cat(sprintf("  full age range, mean l(%d) = %.2e; no closeout weight needed\n",
              max(ages), mean(lx[, ncol(lx)])))

  ## ---- 1. cross-country, within year and sex -----------------------------
  cat(sprintf("\n[1] Cross-country comparison, %s, women and men\n", window))
  cc_pairs <- pairs_within_group(index)
  cat(sprintf("  %s pairs to compare\n", format(nrow(cc_pairs), big.mark = ",")))
  cross_country <- tidy_pair_frame(run_pairs(index, ages, lx, cc_pairs,
                                             start_ages = START_AGES))
  fwrite(cross_country, file.path(RESULTS, "period_cross_country.csv"))
  cat(sprintf("  %s comparisons -> results/period_cross_country.csv\n",
              format(nrow(cross_country), big.mark = ",")))

  ## ---- 2. sex gap, within population and year ----------------------------
  cat(sprintf("\n[2] Sex gap analysis, %s\n", window))
  sex_pairs <- pairs_within_group(index, group_levels = c("Country", "Year"),
                                  vary_level = "Sex")
  sex_gap <- tidy_pair_frame(run_pairs(index, ages, lx, sex_pairs,
                                       start_ages = START_AGES))
  fwrite(sex_gap, file.path(RESULTS, "period_sex_gap.csv"))
  cat(sprintf("  %s comparisons -> results/period_sex_gap.csv\n",
              format(nrow(sex_gap), big.mark = ",")))

  ## ---- 3. time trend, trend_a against trend_b ----------------------------
  cat(sprintf("\n[3] Time trend analysis, %d against %d\n", trend_a, trend_b))
  trend_pairs <- cross_year_pairs(index, trend_a, trend_b)
  cat(sprintf("  %s pairs to compare\n", format(nrow(trend_pairs), big.mark = ",")))
  time_trend <- tidy_pair_frame(run_pairs(index, ages, lx, trend_pairs,
                                          start_ages = START_AGES))
  fwrite(time_trend, file.path(RESULTS, "period_time_trend.csv"))
  cat(sprintf("  %s comparisons -> results/period_time_trend.csv\n",
              format(nrow(time_trend), big.mark = ",")))
  same <- time_trend[Country_A == Country_B]
  if (nrow(same)) {
    fwrite(same, file.path(RESULTS, "period_time_trend_same_population.csv"))
    cat(sprintf("  of which same population: %s -> results/period_time_trend_same_population.csv\n",
                format(nrow(same), big.mark = ",")))
  }

  comparisons <- list("cross-country" = cross_country,
                      "time trend" = time_trend,
                      "sex gap" = sex_gap)
  if (nrow(same)) comparisons[["time trend (same population)"]] <- same

  ## ---- 4. the population framework, N(x) * m(x) --------------------------
  cat("\n[4] Cross-country pairs under the population framework N(x)*m(x)\n")
  cat("  observed deaths from: deaths\n")
  deaths <- observed_deaths(unique(window_tables$Country), year_from, year_to)
  om <- observed_survival_matrix(deaths)
  key_d <- paste(om$index$Country, om$index$Sex, om$index$Year, sep = "\r")
  key_l <- paste(index$Country, index$Sex, index$Year, sep = "\r")
  keep <- key_d %in% key_l
  d_index <- om$index[keep]; d_G <- om$lx[keep, , drop = FALSE]
  d_pairs <- pairs_within_group(d_index)
  cat(sprintf("  %s pairs to compare\n", format(nrow(d_pairs), big.mark = ",")))
  popn <- tidy_pair_frame(run_pairs(d_index, om$ages, d_G, d_pairs,
                                    start_ages = START_AGES))
  fwrite(popn, file.path(RESULTS, "period_cross_country_population.csv"))
  cat(sprintf("  %s comparisons -> results/period_cross_country_population.csv\n",
              format(nrow(popn), big.mark = ",")))

  ## ---- 5. the constant-birth framework, S(x,t) ---------------------------
  cat("\n[5] Cross-country pairs under the constant-birth framework (CAL)\n")
  cb <- constant_birth_frameworks(lifetables, year_from, year_to, CAL_MAX_AGE)
  cal <- cb$on_S; cal_std <- cb$on_D
  if (nrow(cal) == 0) {
    cat(sprintf("  skipped: no population has an uninterrupted %d-year series\n",
                CAL_MAX_AGE))
  } else {
    fwrite(cal, file.path(RESULTS, "period_constant_birth_S.csv"))
    cat(sprintf("  %s comparisons on S(x,t) -> results/period_constant_birth_S.csv\n",
                format(nrow(cal), big.mark = ",")))
    if (nrow(cal_std)) {
      fwrite(cal_std, file.path(RESULTS, "period_constant_birth.csv"))
      cat(sprintf("  %s comparisons on S(x,t)m(x,t) -> results/period_constant_birth.csv\n",
                  format(nrow(cal_std), big.mark = ",")))
    }
  }

  frameworks <- list("life table" = cross_country, "population" = popn)
  if (nrow(cal_std)) frameworks[["constant birth"]] <- cal_std

  ## ---- 6. summaries ------------------------------------------------------
  cat("\n[6] The three comparisons\n")
  by_comparison <- summarise_frames(comparisons)
  by_comparison[, window := window]
  setcolorder(by_comparison, c("comparison", "window"))
  fwrite(by_comparison, file.path(RESULTS, "period_comparison_summary.csv"))
  show <- c("comparison", "start_age", "n_pairs", "pct_with_crossing",
            "pct_multiple_crossings", "median_first_crossing_age", "mean_gap",
            "mean_W1", "mean_2min_PN", "mean_excess_share_pct", "pearson_r")
  print(by_comparison[, ..show], digits = 4)
  cat("  -> results/period_comparison_summary.csv\n")

  cat("\n[7] The three frameworks (cross-country pairs)\n")
  by_framework <- summarise_frames(frameworks, key = "framework")
  if (nrow(cal))
    by_framework <- rbindlist(list(
      by_framework,
      summarise_frames(list("constant birth (S, CAL)" = cal), key = "framework")))
  fwrite(by_framework, file.path(RESULTS, "period_framework_summary.csv"))
  show <- c("framework", "start_age", "n_pairs", "pct_with_crossing",
            "pct_multiple_crossings", "median_first_crossing_age", "mean_gap",
            "mean_W1", "mean_2min_PN", "pearson_r", "pct_gap_off_by_over_1y")
  print(by_framework[, ..show], digits = 4)
  cat("  -> results/period_framework_summary.csv\n")

  cat("\n[8] Identity check: max |W1 - |gap| - 2 min(P,N)|\n")
  for (nm in names(comparisons))
    cat(sprintf("  %-30s %.3e\n", nm,
                max(abs(comparisons[[nm]]$identity_residual))))
  invisible(NULL)
}


# ==========================================================================
# Driver
# ==========================================================================

t_start <- Sys.time()
for (step in wanted) {
  if (step == "period") run_period()
  else if (step == "signed") run_signed()
  else if (step == "2d") run_2d()
}

rule("Tables written")
for (f in sort(list.files(RESULTS, pattern = "[.]csv$", full.names = TRUE)))
  cat(sprintf("  results/%s  (%.1f MB)\n", basename(f),
              file.size(f) / 1e6))
cat(sprintf("\nElapsed: %.1f minutes\n",
            as.numeric(difftime(Sys.time(), t_start, units = "mins"))))
cat("\nNext:  Rscript make_all_figures.R\n")
