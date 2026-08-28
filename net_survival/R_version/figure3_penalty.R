## Figure 3: what crossings cost, in years and as a share of the distance.
##
## Panel (a) plots 2 min(P,N) against the life expectancy gap; panel (b) the
## same quantity as a share of W1, which is the reversal share Lambda.  The
## point of the figure is the concentration: the two measures diverge exactly
## where the life expectancy gap is small.
##
## Also prints the quartile figures the manuscript quotes.
##
##   Rscript figure3_penalty.R

FIG3_SAMPLE <- 9000

## The scatter panels are thinned to keep the PNG small.  Which 9,000 of the
## 69,188 pairs are drawn is a cosmetic choice; R's sampler cannot reproduce
## numpy's, so the clouds are equivalent rather than identical point for point.
## Every printed number, and every line drawn over the cloud, uses all pairs.
thin <- function(df, n = FIG3_SAMPLE, seed = 0) {
  if (nrow(df) <= n) return(df)
  set.seed(seed)
  df[sort(sample.int(nrow(df), n))]
}


figure3_build <- function(df, path) {
  point <- thin(df)

  pa <- ggplot(point, aes(ex_diff, 2 * min_PN)) +
    geom_point(size = 0.9, alpha = 0.30, colour = BLUE, stroke = 0) +
    labs(x = "Gap in life expectancy at birth (years)", y = "2·min(P,N) (years)") +
    theme_pub() +
    panel_title("a", "In years")

  edges <- unname(stats::quantile(df$ex_diff, c(0, .25, .5, .75, 1), type = 7))
  bands <- data.table::rbindlist(lapply(seq_len(4), function(i) {
    lo <- edges[i]; hi <- edges[i + 1]
    band <- df[ex_diff >= lo & ex_diff <= hi]
    data.table::data.table(lo = lo, hi = hi,
                           m = 100 * mean(band$reversal_share))
  }))
  pb <- ggplot(point, aes(ex_diff, 100 * reversal_share)) +
    geom_point(size = 0.9, alpha = 0.30, colour = VERMILLION, stroke = 0) +
    ## Quartile means make the concentration legible against the scatter.
    geom_segment(data = bands, aes(x = lo, xend = hi, y = m, yend = m,
                                   colour = "quartile mean"),
                 linewidth = 0.85, inherit.aes = FALSE) +
    scale_colour_manual(values = c("quartile mean" = INK)) +
    labs(x = "Gap in life expectancy at birth (years)",
         y = "Reversal share Λ (%)") +
    theme_pub() +
    theme(legend.position = "inside", legend.position.inside = c(0.98, 0.98),
          legend.justification = c(1, 1)) +
    panel_title("b", "As a share of W₁")

  save_fig(pa + pb, path, width = 9.6, height = 4.0)
}


figure3_main <- function() {
  df <- result("period_cross_country.csv")
  rule("FIGURE 3  what crossings cost")
  penalty <- 2 * df$min_PN
  ## Two different "share of the distance" figures, easily conflated: the ratio
  ## of the means, and the mean of the per-pair ratios.  The manuscript's
  ## "about 11%" is the second.
  cat(sprintf("  mean 2min(P,N) %.3f y, mean W1 %.2f y\n",
              mean(penalty), mean(df$W1)))
  cat(sprintf("  ratio of the means          %5.1f%%\n",
              100 * mean(penalty) / mean(df$W1)))
  cat(sprintf("  mean of the per-pair ratios %5.1f%%   <- the paper's figure\n",
              100 * mean(df$reversal_share)))
  edges <- unname(stats::quantile(df$ex_diff, c(0, .25, .5, .75, 1), type = 7))
  for (i in seq_len(4)) {
    lo <- edges[i]; hi <- edges[i + 1]
    band <- df[ex_diff >= lo & ex_diff <= hi]
    cat(sprintf("  quartile %d of the gap (%5.2f-%5.2f y): Lambda = %6.2f%%\n",
                i, lo, hi, 100 * mean(band$reversal_share)))
  }
  figure3_build(df, file.path(FIGURES, "figure3_penalty.png"))
  invisible(0)
}
