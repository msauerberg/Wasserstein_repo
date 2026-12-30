## Figure D1: W1 against two established dissimilarity measures.
##
## Panel (a) the non-overlap index against W1; panel (b) the error of the
## pure-shift approximation (1 - J) ~ 2 p(M) W1 / (1 + p(M) W1); panel (c) the
## Kullback-Leibler divergence against W1.
##
## The point is that both measures rank pairs of populations much as W1 does,
## while neither is in years nor reduces to a difference in means.
##
##   Rscript figureD1_other_measures.R

## The modal density p(M) of each population's d(x), keyed for merging.
modal_density <- function() {
  tables <- load_period_lifetables()
  sm <- survivorship_matrix(tables)
  dx <- dx_from_lx_matrix(sm$lx)
  out <- data.table::copy(sm$index)
  out[, modal_density := apply(dx, 1, max)]
  data.table::setnames(out, "Country", "Country_A")
  out
}


figureD1_build <- function(df, path) {
  point <- thin(df)

  fmt_rr <- function(x, y) {
    ok <- is.finite(x) & is.finite(y)
    sprintf("r = %.3f\nρ = %.3f", stats::cor(x[ok], y[ok]),
            stats::cor(x[ok], y[ok], method = "spearman"))
  }

  pa <- ggplot(point, aes(W1, Jaccard)) +
    geom_point(size = 0.9, alpha = 0.30, colour = BLUE, stroke = 0) +
    annotate("text", x = Inf, y = -Inf, label = fmt_rr(df$W1, df$Jaccard),
             hjust = 1.05, vjust = -0.3, size = 10 / .pt, colour = INK_SOFT,
             family = FONT, lineheight = 1.5) +
    labs(x = "Wasserstein distance W₁ (years)", y = "Non-overlap index 1−J") +
    theme_pub() + panel_title("a", "Non-overlap index")

  pb <- ggplot(point, aes(W1, approx_error)) +
    geom_point(size = 0.9, alpha = 0.30, colour = GREEN, stroke = 0) +
    geom_hline(yintercept = 0, colour = RULE, linewidth = 0.4) +
    annotate("text", x = Inf, y = Inf,
             label = sprintf("mean %+.3f\nmean |error| %.3f",
                             mean(df$approx_error, na.rm = TRUE),
                             mean(abs(df$approx_error), na.rm = TRUE)),
             hjust = 1.05, vjust = 1.3, size = 10 / .pt, colour = INK_SOFT,
             family = FONT, lineheight = 1.5) +
    labs(x = "Wasserstein distance W₁ (years)",
         y = "Pure-shift approximation error") +
    theme_pub() + panel_title("b", "Where the approximation fails")

  pc <- ggplot(point, aes(W1, KL)) +
    geom_point(size = 0.9, alpha = 0.30, colour = VERMILLION, stroke = 0) +
    annotate("text", x = -Inf, y = Inf, label = fmt_rr(df$W1, df$KL),
             hjust = -0.1, vjust = 1.3, size = 10 / .pt, colour = INK_SOFT,
             family = FONT, lineheight = 1.5) +
    labs(x = "Wasserstein distance W₁ (years)",
         y = "Kullback–Leibler divergence") +
    theme_pub() + panel_title("c", "KL divergence")

  save_fig(pa + pb + pc, path, width = 13.2, height = 3.9)
}


figureD1_main <- function() {
  rule("FIGURE D1  W1 against the non-overlap index and KL divergence")
  df <- result("period_cross_country.csv")
  md <- modal_density()
  df <- merge(df, md, by = c("Country_A", "Sex", "Year"), all.x = TRUE,
              sort = FALSE)
  ## First-order expansion of 1 - J in a pure location shift of size W1.
  tv <- pmin(df$modal_density * df$W1, 1)
  df[, approx_error := (2 * tv / (1 + tv)) - Jaccard]

  for (x in list(c("non-overlap index", "Jaccard"), c("KL divergence", "KL"))) {
    ok <- df[is.finite(get(x[2])) & is.finite(W1)]
    cat(sprintf("  %-20s r = %.4f   rho = %.4f   n = %s\n", x[1],
                stats::cor(ok$W1, ok[[x[2]]]),
                stats::cor(ok$W1, ok[[x[2]]], method = "spearman"),
                format(nrow(ok), big.mark = ",")))
  }
  cat(sprintf("  pure-shift approximation: mean error %+.4f, mean |error| %.4f\n",
              mean(df$approx_error, na.rm = TRUE),
              mean(abs(df$approx_error), na.rm = TRUE)))
  figureD1_build(df, file.path(FIGURES, "figureD1_other_measures.png"))
  invisible(0)
}
