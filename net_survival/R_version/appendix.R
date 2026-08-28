## Appendix: the framework comparison, its figure, and Table A1.
##
##  * Figure A1 -- share of comparisons with at least one crossing, by year and
##                 framework;
##  * Table A1  -- the three frameworks on the cross-country pairs.
##
## That is the whole appendix of the manuscript.
##
##   Rscript appendix.R

## The curve each framework is compared on, and the colour it is drawn in.
FRAMEWORKS <- list(
  "life table" = list(csv = "period_cross_country.csv", colour = BLUE),
  "constant birth" = list(csv = "period_constant_birth.csv", colour = GREEN),
  "population" = list(csv = "period_cross_country_population.csv",
                      colour = VERMILLION))


load_frameworks <- function() {
  out <- list()
  for (name in names(FRAMEWORKS)) {
    csv <- FRAMEWORKS[[name]]$csv
    if (!file.exists(file.path(RESULTS, csv))) {
      cat(sprintf("  %s: %s not found, skipped\n", name, csv))
      next
    }
    out[[name]] <- result(csv)
  }
  out
}


# --------------------------------------------------------------------------
# Figure A1
# --------------------------------------------------------------------------

figure_a1 <- function(frames, path) {
  colours <- stats::setNames(vapply(FRAMEWORKS, function(f) f$colour, character(1)),
                             names(FRAMEWORKS))
  panels <- lapply(seq_along(c("", "_30")), function(i) {
    suffix <- c("", "_30")[i]
    label <- c("All ages", "No mortality below age 30")[i]
    d <- data.table::rbindlist(lapply(names(frames), function(name) {
      f <- frames[[name]]
      f[, .(share = 100 * mean(get(paste0("has_crossing", suffix)))),
        by = .(Year)][, framework := name][]
    }))
    d[, framework := factor(framework, levels = names(FRAMEWORKS))]
    p <- ggplot(d, aes(Year, share, colour = framework)) +
      geom_line(linewidth = 0.7) +
      scale_colour_manual(values = colours, drop = TRUE) +
      scale_y_continuous(limits = c(0, 100)) +
      labs(x = "Year",
           y = if (i == 1) "Comparisons with a crossing (%)" else NULL) +
      theme_pub() +
      theme(legend.position = if (i == 1) "inside" else "none",
            legend.position.inside = c(0.02, 0.02),
            legend.justification = c(0, 0)) +
      panel_title(c("a", "b")[i], label)
    p
  })
  save_fig(panels[[1]] + panels[[2]], path, width = 9.6, height = 3.9)
}


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------

APPENDIX_COLS <- c("n_pairs", "pct_with_crossing", "pct_multiple_crossings",
                   "median_first_crossing_age", "mean_gap", "mean_2min_PN",
                   "mean_reversal_share", "mean_advantage_regimes", "pearson_r",
                   "pct_gap_off_by_over_1y")

table_a1 <- function() {
  rule("TABLE A1  the three frameworks, cross-country pairs")
  t <- result("period_framework_summary.csv")
  show <- c("framework", "start_age", APPENDIX_COLS)
  print(t[, ..show], digits = 5)
  invisible(0)
}


appendix_main <- function() {
  frames <- load_frameworks()
  rule("FIGURE A1  crossing share by year and framework")
  figure_a1(frames, file.path(FIGURES, "figureA1_crossing_share.png"))
  table_a1()
  invisible(0)
}
