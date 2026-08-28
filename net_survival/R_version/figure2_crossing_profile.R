## Figure 2: how many crossings occur, and at what age the first one falls.
##
## Life table framework only.  Panel (a) is the distribution of the number of
## crossings per comparison, panel (b) the distribution of the age at which the
## first crossing falls, both for all ages and under the counterfactual of no
## mortality below age 30.
##
##   Rscript figure2_crossing_profile.R

FIG2_MAX_SHOWN <- 6            # crossings above this are pooled into "6+"
FIG2_AGE_MAX <- 110
FIG2_RANGES <- list(list(suffix = "", label = "All ages", colour = BLUE),
                    list(suffix = "_30", label = "No mortality below age 30",
                         colour = VERMILLION))


figure2_build <- function(df, path) {
  labels <- vapply(FIG2_RANGES, function(x) x$label, character(1))
  colours <- stats::setNames(vapply(FIG2_RANGES, function(x) x$colour, character(1)),
                             labels)

  ## (a) number of crossings
  bars <- data.table::rbindlist(lapply(FIG2_RANGES, function(x) {
    counts <- pmin(df[[paste0("n_crossings", x$suffix)]], FIG2_MAX_SHOWN)
    tab <- table(factor(counts, levels = 0:FIG2_MAX_SHOWN))
    data.table::data.table(k = 0:FIG2_MAX_SHOWN,
                           share = 100 * as.numeric(tab) / length(counts),
                           range = x$label)
  }))
  bars[, range := factor(range, levels = labels)]
  tick_labels <- c(as.character(0:(FIG2_MAX_SHOWN - 1)), paste0(FIG2_MAX_SHOWN, "+"))
  pa <- ggplot(bars, aes(k, share, fill = range)) +
    geom_col(position = position_dodge(width = 0.76), width = 0.35,
             colour = "white", linewidth = 0.18) +
    scale_fill_manual(values = colours) +
    scale_x_continuous(breaks = 0:FIG2_MAX_SHOWN, labels = tick_labels) +
    scale_y_continuous(breaks = seq(0, 40, by = 5)) +
    labs(x = "Number of crossings", y = "Share of comparisons (%)") +
    theme_pub() +
    theme(legend.position = "inside", legend.position.inside = c(0.98, 0.98),
          legend.justification = c(1, 1)) +
    panel_title("a", "How often the curves cross")

  ## (b) age at the first crossing
  hist_data <- data.table::rbindlist(lapply(FIG2_RANGES, function(x) {
    v <- df[[paste0("first_crossing_age", x$suffix)]]
    data.table::data.table(age = as.numeric(v[!is.na(v)]), range = x$label)
  }))
  hist_data[, range := factor(range, levels = labels)]
  medians <- hist_data[, .(m = as.numeric(stats::median(age))), by = range]
  breaks <- seq(0, FIG2_AGE_MAX + 5, by = 5)
  ## The median labels sit at fixed heights beside their own rule, which needs
  ## the y range before the plot is drawn.
  ## Bins are closed on the left, [30, 35), as numpy's histogram makes them.
  ## Not a detail: under the age-30 counterfactual a large share of first
  ## crossings falls exactly on age 30, and R's default right-closed bins would
  ## put that spike in the wrong bin.
  nb <- length(breaks) - 1L
  dens <- lapply(labels, function(l)
    graphics::hist(hist_data[range == l]$age, breaks = breaks,
                   right = FALSE, plot = FALSE)$density)
  names(dens) <- labels
  top <- max(unlist(dens)) * 1.05
  medians[, y := top * c(0.62, 0.53)]

  ## Filled bins with a single outline traced over their tops, which is what
  ## matplotlib's histtype="stepfilled" plus "step" draws: no rules between
  ## adjacent bins, so the two overlaid distributions stay readable.
  bins <- data.table::rbindlist(lapply(labels, function(l)
    data.table::data.table(xmin = breaks[-length(breaks)], xmax = breaks[-1],
                           d = dens[[l]], range = l)))
  outline <- data.table::rbindlist(lapply(labels, function(l)
    data.table::data.table(x = c(breaks[1], breaks[seq_len(nb)],
                                 breaks[nb + 1L]),
                           y = c(0, dens[[l]], 0), range = l)))
  bins[, range := factor(range, levels = labels)]
  outline[, range := factor(range, levels = labels)]

  pb <- ggplot() +
    geom_rect(data = bins, aes(xmin = xmin, xmax = xmax, ymin = 0, ymax = d,
                               fill = range), alpha = 0.35) +
    geom_step(data = outline, aes(x, y, colour = range), direction = "hv",
              linewidth = 0.63) +
    geom_vline(data = medians, aes(xintercept = m, colour = range),
               linewidth = 0.5, linetype = "22", show.legend = FALSE) +
    geom_text(data = medians, aes(x = m, y = y, label = sprintf("median %.0f", m),
                                  colour = range),
              hjust = -0.12, size = 10 / .pt, family = FONT,
              show.legend = FALSE, inherit.aes = FALSE) +
    scale_fill_manual(values = colours) +
    scale_colour_manual(values = colours) +
    scale_x_continuous(breaks = seq(0, FIG2_AGE_MAX, by = 20)) +
    coord_cartesian(xlim = c(0, FIG2_AGE_MAX), ylim = c(0, top)) +
    labs(x = "Age at the first crossing", y = "Density") +
    theme_pub() +
    theme(legend.position = "inside", legend.position.inside = c(0.98, 0.98),
          legend.justification = c(1, 1)) +
    panel_title("b", "Where the first crossing falls")

  save_fig(pa + pb, path, width = 9.6, height = 3.9)
}


figure2_main <- function() {
  df <- result("period_cross_country.csv")
  rule("FIGURE 2  crossing profile, life table framework")
  cat(sprintf("  %s cross-country comparisons, 1990-2020\n",
              format(nrow(df), big.mark = ",")))
  for (x in FIG2_RANGES) {
    n <- df[[paste0("n_crossings", x$suffix)]]
    first <- df[[paste0("first_crossing_age", x$suffix)]]
    cat(sprintf("  %-28s none %5.1f%%   one %5.1f%%   >1 %5.1f%%   max %2d   median first age %.0f\n",
                x$label, 100 * mean(n == 0), 100 * mean(n == 1), 100 * mean(n > 1),
                max(n), stats::median(first, na.rm = TRUE)))
  }
  figure2_build(df, file.path(FIGURES, "figure2_crossing_profile.png"))
  invisible(0)
}
