## Figure 1: the Wasserstein distance, the life expectancy gap, and Z(x).
##
## Two example pairs, one per row.  Japan against the United States (women,
## 2019) never cross, so W1 equals the life expectancy gap.  England & Wales
## against Iceland (1849) have indistinguishable life expectancies but cross at
## age 44, so almost the whole distance is reversal.
##
## Also prints Table 3, the numbers the manuscript quotes for both pairs,
## including Lambda and Psi.
##
##   Rscript figure1_mechanism.R

## (country, sex, year) keys and the names used in the figure.
FIG1_NO_CROSS <- list(c("JPN", "Women", "2019"), c("USA", "Women", "2019"))
FIG1_CROSS    <- list(c("GBRCENW", "Both", "1849"), c("ISL", "Both", "1849"))
FIG1_PLAIN <- c("JPN|Women|2019" = "Japan", "USA|Women|2019" = "United States",
                "GBRCENW|Both|1849" = "England & Wales", "ISL|Both|1849" = "Iceland")
FIG1_COLUMNS <- c("Age-at-death distribution d(x)", "Survivorship function l(x)",
                  "Crossover indicator Z(x)")

## Where the legend of the d(x) panel goes, by row: upper left for the 2019
## pair, upper right for the 1849 pair, whose density peaks at age 0 and again
## in the seventies and so fills the left of the panel.
FIG1_LEGEND <- list(c(0.02, 0.98), c(0.98, 0.98))
## Where the block of summary statistics goes in the l(x) panel: lower left for
## the 2019 pair, whose curves stay near one until late; upper right for the
## 1849 pair, whose curves fall away early and leave the top right free.
FIG1_STATS <- list(c(0.03, 0.04, 0, 0), c(0.97, 0.97, 1, 1))


figure1_build <- function(index, ages, lx, path) {
  letters6 <- c("a", "b", "c", "d", "e", "f")
  panels <- list()
  rows <- list()

  for (r in 1:2) {
    pair <- if (r == 1) FIG1_NO_CROSS else FIG1_CROSS
    ka <- pair[[1]]; kb <- pair[[2]]
    find <- function(k) which(index$Country == k[1] & index$Sex == k[2] &
                                index$Year == as.integer(k[3]))
    ia <- find(ka); ib <- find(kb)
    la <- lx[ia, ]; lb <- lx[ib, ]
    ## The identity assumes A is the longer-lived member of the pair.
    if (sum(lb[-1]) > sum(la[-1])) {
      tmp <- ka; ka <- kb; kb <- tmp
      tmp <- la; la <- lb; lb <- tmp
    }
    da <- dx_from_lx(la); db <- dx_from_lx(lb)
    res <- compare_survival(ages, matrix(la, 1), matrix(lb, 1))
    Z <- as.vector(cumulative_hazard_difference(matrix(la, 1), matrix(lb, 1)))
    crossings <- ages[as.vector(crossing_matrix(matrix(Z, 1)))]
    name_a <- unname(FIG1_PLAIN[paste(ka, collapse = "|")])
    name_b <- unname(FIG1_PLAIN[paste(kb, collapse = "|")])

    rows[[r]] <- data.table::data.table(
      A = name_a, B = name_b, e0_A = res$ex_A, e0_B = res$ex_B,
      gap = res$ex_diff, W1 = res$W1, two_min_PN = 2 * res$min_PN,
      Lambda = res$reversal_share, Psi = res$advantage_regimes,
      n_crossings = res$n_crossings,
      crossing_ages = if (nzchar(res$crossing_ages)) res$crossing_ages else "-")

    xlab <- if (r == 2) "Age" else NULL
    lg <- FIG1_LEGEND[[r]]
    st <- FIG1_STATS[[r]]

    ## (a) / (d) the two age-at-death distributions
    dd <- data.table::data.table(age = rep(ages, 2), d = c(da, db),
                                 who = factor(rep(c(name_a, name_b), each = length(ages)),
                                              levels = c(name_a, name_b)))
    p1 <- ggplot(dd, aes(age, d, colour = who)) +
      geom_line(linewidth = 0.7) +
      scale_colour_manual(values = stats::setNames(c(AHEAD, BEHIND), c(name_a, name_b))) +
      labs(x = xlab, y = "d(x)") +
      theme_pub() +
      theme(legend.position = "inside", legend.position.inside = lg,
            legend.justification = c(lg[1], lg[2])) +
      panel_title(letters6[3 * (r - 1) + 1], FIG1_COLUMNS[1])

    ## (b) / (e) survivorship, shaded by which population is ahead
    sd_ <- data.table::data.table(age = ages, la = la, lb = lb)
    stats_txt <- sprintf(
      "Δe₀ = %.2f y\nW₁ = %.2f y\n2·min(P,N) = %.2f y\nΛ = %.3f, Ψ = %.2f",
      res$ex_diff, res$W1, 2 * res$min_PN, res$reversal_share, res$advantage_regimes)
    ## Two ribbons rather than one, because a ribbon cannot change colour along
    ## its length: the first fills the stretches where A is ahead, the second
    ## the stretches where it is behind, each collapsing to zero height
    ## elsewhere.  That is what matplotlib's fill_between(where=...) does.
    sd_[, `:=`(ahead_lo = ifelse(la >= lb, lb, la), ahead_hi = la,
               behind_lo = la, behind_hi = ifelse(la < lb, lb, la))]
    p2 <- ggplot(sd_, aes(age)) +
      geom_ribbon(aes(ymin = ahead_lo, ymax = ahead_hi, fill = "l_A > l_B"),
                  alpha = 0.18, colour = NA) +
      geom_ribbon(aes(ymin = behind_lo, ymax = behind_hi, fill = "l_A < l_B"),
                  alpha = 0.25, colour = NA) +
      geom_line(aes(y = la), colour = AHEAD, linewidth = 0.7) +
      geom_line(aes(y = lb), colour = BEHIND, linewidth = 0.7) +
      scale_fill_manual(values = c("l_A > l_B" = AHEAD, "l_A < l_B" = BEHIND),
                        breaks = c("l_A > l_B", "l_A < l_B"),
                        guide = if (any(la < lb)) "legend" else "none") +
      annotate("text", x = st[1] * max(ages), y = st[2], label = stats_txt,
               hjust = st[3], vjust = st[4], size = 10 / .pt, colour = INK_SOFT,
               family = FONT, lineheight = 1.5) +
      labs(x = xlab, y = "l(x)") +
      theme_pub() +
      theme(legend.position = if (any(la < lb)) "inside" else "none",
            legend.position.inside = c(0.02, 0.02),
            legend.justification = c(0, 0)) +
      panel_title(letters6[3 * (r - 1) + 2], FIG1_COLUMNS[2])

    ## (c) / (f) Z(x): negative wherever A survives B, so a sign change is a
    ## crossing
    zd <- data.table::data.table(age = ages, Z = Z)
    zd <- zd[is.finite(Z)]
    p3 <- ggplot(zd, aes(age, Z)) +
      geom_hline(yintercept = 0, colour = RULE, linewidth = 0.4) +
      geom_ribbon(aes(ymin = 0, ymax = pmax(Z, 0)), fill = BEHIND, alpha = 0.28) +
      geom_ribbon(aes(ymin = pmin(Z, 0), ymax = 0), fill = AHEAD, alpha = 0.28) +
      geom_line(colour = INK, linewidth = 0.63) +
      labs(x = xlab, y = "Z(x)") +
      theme_pub() +
      panel_title(letters6[3 * (r - 1) + 3], FIG1_COLUMNS[3])
    for (age in crossings)
      p3 <- p3 + geom_vline(xintercept = age, colour = INK_SOFT, linewidth = 0.4,
                            linetype = "22") +
        annotate("text", x = age, y = 0, label = sprintf("age %g", age),
                 hjust = -0.15, vjust = -0.6, size = 10 / .pt, colour = INK,
                 family = FONT)
    p3 <- p3 + annotate("text", x = 0.03 * max(ages), y = -Inf,
                        label = if (!length(crossings)) "no sign change"
                        else sprintf("%d sign change%s", length(crossings),
                                     if (length(crossings) > 1) "s" else ""),
                        hjust = 0, vjust = -0.7, size = 10 / .pt,
                        colour = INK_SOFT, family = FONT)

    panels <- c(panels, list(p1, p2, p3))
  }

  fig <- patchwork::wrap_plots(panels, nrow = 2, ncol = 3)
  save_fig(fig, path, width = 12.6, height = 6.8)
  data.table::rbindlist(rows)
}


figure1_main <- function() {
  rule("FIGURE 1  the mechanism in two examples")
  tables <- load_period_lifetables()
  sm <- survivorship_matrix(tables)
  out <- figure1_build(sm$index, sm$ages, sm$lx,
                       file.path(FIGURES, "figure1_mechanism.png"))
  print(out, digits = 5)
  cat("\n  (Table 3 of the manuscript)\n")
  invisible(0)
}
