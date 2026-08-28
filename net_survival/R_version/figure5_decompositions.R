## Figure 5: the two decompositions applied to mortality improvement over time.
##
## Left column: W1 split into shift and dispersion.  Right column: W2 squared
## split into location, size and shape.  One row per sex, stacked shares by
## period, for the within-country comparisons.
##
## The finding is a trend: mortality improvement has become steadily more of a
## translation of the whole age-at-death distribution and less of a
## compression.
##
## The W1 split behind the left column is the one computed by the published
## reference implementation in functions_reference.R.
##
##   Rscript figure5_decompositions.R

FIG5_W1_PARTS <- list(c("shift_share", "shift", BLUE),
                      c("dispersion_share", "dispersion", GOLD))
FIG5_W2_PARTS <- list(c("location_share", "location", BLUE),
                      c("size_share", "size", GOLD),
                      c("shape_share", "shape", GREEN))
FIG5_SEXES <- c("Women", "Men")


figure5_panel <- function(sub, parts, periods, letter, title) {
  labels <- vapply(parts, function(p) p[2], character(1))
  colours <- stats::setNames(vapply(parts, function(p) p[3], character(1)), labels)
  d <- data.table::rbindlist(lapply(parts, function(p)
    data.table::data.table(
      Period = periods,
      share = vapply(periods, function(pp) 100 * mean(sub[Period == pp][[p[1]]]),
                     numeric(1)),
      part = p[2])))
  ## Stack in the order the parts are listed, first at the bottom.
  d[, part := factor(part, levels = rev(labels))]
  d[, Period := factor(Period, levels = periods)]
  d[, label := ifelse(share > 7, sprintf("%.0f", share), "")]

  ggplot(d, aes(Period, share, fill = part)) +
    geom_col(width = 0.62, colour = "white", linewidth = 0.22) +
    geom_text(aes(label = label), position = position_stack(vjust = 0.5),
              colour = "white", size = 10 / .pt, family = FONT) +
    scale_fill_manual(values = colours, breaks = labels) +
    scale_y_continuous(expand = expansion(0)) +
    coord_cartesian(ylim = c(0, 100)) +
    labs(x = NULL, y = NULL) +
    theme_pub() +
    theme(legend.position = "top", legend.justification = "center") +
    panel_title(letter, title)
}


figure5_build <- function(df, path) {
  periods <- sort(unique(df$Period))
  letters4 <- c("a", "b", "c", "d")
  panels <- list()
  for (i in seq_along(FIG5_SEXES)) {
    sub <- df[Sex == FIG5_SEXES[i]]
    for (j in 1:2) {
      parts <- if (j == 1) FIG5_W1_PARTS else FIG5_W2_PARTS
      name <- if (j == 1) "W₁" else "W₂"
      p <- figure5_panel(sub, parts, periods, letters4[2 * (i - 1) + j],
                         sprintf("%s, %s", FIG5_SEXES[i], name))
      ## One legend per column, above the top row, as in the Python figure.
      if (i > 1) p <- p + theme(legend.position = "none")
      if (i == length(FIG5_SEXES)) p <- p + labs(x = "Period")
      if (j == 1) p <- p + labs(y = "Share of the distance (%)")
      panels <- c(panels, list(p))
    }
  }
  fig <- patchwork::wrap_plots(panels, nrow = length(FIG5_SEXES), ncol = 2)
  save_fig(fig, path, width = 9.8, height = 3.6 * length(FIG5_SEXES))
}


figure5_main <- function() {
  rule("FIGURE 5  the two decompositions, within-country improvement")
  df <- result("decomposition_within_country.csv")
  for (period in sort(unique(df$Period))) {
    sub <- df[Period == period]
    cat(sprintf("  %s: shift %5.1f%%   location %5.1f%%   (n = %d)\n", period,
                100 * mean(sub$shift_share), 100 * mean(sub$location_share),
                nrow(sub)))
  }
  figure5_build(df, file.path(FIGURES, "figure5_decompositions.png"))
  table4()
  invisible(0)
}


## Table 4: both decompositions, as the manuscript reports them.
table4 <- function() {
  rule("TABLE 4  the two decompositions")
  s <- result("decomposition_summary.csv")
  show <- intersect(c("comparison", "Period", "Year", "Sex", "n_pairs",
                      "mean_W1", "share_shift_pct", "share_dispersion_pct",
                      "mean_W2_squared", "share_location_pct",
                      "share_size_pct", "share_shape_pct"), names(s))
  print(s[, ..show], digits = 4)
  invisible(0)
}
