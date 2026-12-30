## Figure E1: the two-dimensional extension over age and cause of death.
##
## France against the United States, 2015 to 2019.  Deaths are grouped into
## cancer, cardiovascular disease, external causes and a residual category, and
## the transport cost is
##
##   M_ij = |x_i - x_j| + lambda * 1{c_i != c_j},
##
## so lambda is the price in years of moving a death between causes.  The
## figure plots the one-dimensional (age-only) distance against the
## two-dimensional one at several values of lambda, one panel per sex.
##
## The cause-of-death input comes from the Human Cause-of-Death Database and
## must be downloaded by hand into ../data -- see download_data.py.  If it is
## absent this script says so and exits without touching anything.
##
##   Rscript figureE1_causes.R

HCD_URL <- "https://mortality.org/Data/HCD"
FIGE1_SEXES <- c("Women", "Men")


figureE1_build <- function(df, lambdas, path) {
  series_cols <- c("W1", sprintf("W2d_lambda%g", lambdas))
  long <- data.table::rbindlist(lapply(series_cols, function(s)
    data.table::data.table(year = df$year, sex = df$sex, value = df[[s]],
                           series = s)))
  labels <- c("Age only (one-dimensional)",
              sprintf("Age and cause, λ = %g", lambdas))
  names(labels) <- series_cols
  colours <- stats::setNames(c(INK, SERIES[seq_along(lambdas)]), series_cols)
  long[, series := factor(series, levels = series_cols)]

  ## One y axis for both panels, taken from the men's range plus the headroom
  ## the legend needs, so the legend clears every line instead of sitting over
  ## one.  The women's series are checked to fit inside it.
  men <- long[sex == "Men"]
  low <- min(men$value); high <- max(men$value)
  pad <- 0.05 * (high - low)
  low <- low - pad; high <- high + pad
  top <- high + 0.62 * (high - low)
  women_max <- max(long[sex == "Women"]$value)
  if (women_max > high) {
    head_room <- top - high
    high <- women_max + pad
    top <- high + head_room
  }

  years <- sort(unique(df$year))
  panels <- lapply(seq_along(FIGE1_SEXES), function(i) {
    sub <- long[sex == FIGE1_SEXES[i]]
    p <- ggplot(sub, aes(year, value, colour = series)) +
      geom_line(linewidth = 0.7) +
      geom_point(size = 1.4) +
      scale_colour_manual(values = colours, labels = labels) +
      scale_x_continuous(breaks = years,
                         limits = c(min(years) - 0.15, max(years) + 0.15)) +
      coord_cartesian(ylim = c(low, top)) +
      labs(x = if (i == length(FIGE1_SEXES)) "Year" else NULL,
           y = "Distance (years)") +
      theme_pub() +
      theme(legend.position = "none") +
      panel_title(c("a", "b")[i], FIGE1_SEXES[i])
    if (i == length(FIGE1_SEXES))
      p <- p + theme(legend.position = "inside",
                     legend.position.inside = c(0.02, 0.98),
                     legend.justification = c(0, 1)) +
        guides(colour = guide_legend(ncol = 2))
    p
  })
  save_fig(patchwork::wrap_plots(panels, ncol = 1), path,
           width = 9.0, height = 3.5 * length(FIGE1_SEXES))
}


figureE1_main <- function() {
  rule("FIGURE E1  age and cause of death, France against the USA")
  path <- file.path(RESULTS, "2d_pairs_all_cause.csv")
  if (!file.exists(path)) {
    cat("  The two-dimensional results are missing, which normally means\n")
    cat("  the cause-of-death input has not been downloaded.\n")
    cat(sprintf("  Get it by hand from %s and put the CSV files in\n", HCD_URL))
    cat(sprintf("  %s, then run  Rscript compute_results.R\n", DATA))
    return(invisible(1))
  }
  df <- result("2d_pairs_all_cause.csv")[framework == "life table"]
  lambda_cols <- grep("^W2d_lambda", names(df), value = TRUE)
  lambdas <- sort(as.numeric(sub("^W2d_lambda", "", lambda_cols)))
  cat(sprintf("  %d country-years, lambda in {%s}\n", nrow(df),
              paste(lambdas, collapse = ", ")))
  ## The substantive question is not which sex has the larger distance but
  ## which gains more from adding the cause dimension: that is what says whose
  ## cause-of-death mix differs more, relative to the difference in age at
  ## death.
  top <- lambdas[length(lambdas)]
  for (this_sex in FIGE1_SEXES) {
    sub <- df[df$sex == this_sex]
    if (!nrow(sub)) next
    one <- mean(sub$W1); two <- mean(sub[[sprintf("W2d_lambda%g", top)]])
    cat(sprintf("  %-6s mean 1D %.3f y   mean 2D (lambda=%g) %.3f y   increment %+.3f y (%+.1f%%)\n",
                this_sex, one, top, two, two - one, 100 * (two / one - 1)))
  }
  figureE1_build(df[df$sex %in% FIGE1_SEXES], lambdas,
                file.path(FIGURES, "figureE1_causes.png"))
  invisible(0)
}
