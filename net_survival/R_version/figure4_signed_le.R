## Figure 4: W1 decomposed as a sign-weighted life expectancy gap.
##
## (a) contributions of each age to the gap and to W1 for US and Czech men, 2019;
## (b) remaining life expectancy and its sign-weighted counterpart, US men;
## (c) mean contributions by age band, cross-country pairs with Lambda > 0.05.

FIG6_EXAMPLE <- "USA vs Czechia, men 2019"

figure4_main <- function() {
  rule("FIGURE 4  W1 as a sign-weighted life expectancy gap")
  ex <- result("signed_examples_by_age.csv")[example == FIG6_EXAMPLE]
  cross <- ex$age[c(FALSE, diff(ex$sigma) != 0)]
  mark <- geom_vline(xintercept = cross, colour = INK_SOFT, linewidth = 0.35,
                     linetype = "dashed")
  zero <- geom_hline(yintercept = 0, colour = RULE, linewidth = 0.35)
  corner <- theme(legend.position = "inside", legend.position.inside = c(0.98, 0.98),
                  legend.justification = c(1, 1))
  lines <- function(cols, labels, colours, ylab) {
    d <- data.table::melt(ex, id.vars = "age", measure.vars = cols)
    ggplot(d, aes(age, value, colour = variable)) + zero + mark +
      geom_line(linewidth = 0.7) +
      scale_colour_manual(values = stats::setNames(colours, cols), labels = labels) +
      labs(x = "Age", y = ylab) + theme_pub() + corner
  }
  a <- lines(c("Ce", "CW"), c(expression("to " * Delta * e[0]), expression("to " * W[1])),
             c(BLUE, VERMILLION), "Contribution (years)") +
    panel_title("a", "Contributions by age")
  b <- lines(c("e_A", "etilde_A"), c(expression(e[A](x)), expression(e[A]^s*(x))),
             c(INK, VERMILLION), "Years") + panel_title("b", "Remaining life expectancy")
  d <- result("signed_crossing_by_age.csv")
  d[, age_band := factor(age_band, levels = SIGNED_LABELS)]
  d[, quantity := factor(quantity, levels = c("gap", "W1", "2min(P,N)"))]
  p <- ggplot(d, aes(age_band, mean_contribution, fill = quantity)) +
    geom_col(position = position_dodge(0.8), width = 0.74) + zero +
    scale_fill_manual(values = c(BLUE, VERMILLION, GREEN),
                      labels = c(expression(Delta * e[0]), expression(W[1]), "2min(P,N)")) +
    labs(x = "Age band", y = "Mean contribution (years)") + theme_pub() +
    theme(legend.position = "inside", legend.position.inside = c(0.02, 0.98),
          legend.justification = c(0, 1)) +
    panel_title("c", sprintf("Pairs with Λ > 0.05 (n = %s)",
                             format(d$n_pairs[1], big.mark = ",")))
  save_fig(patchwork::wrap_plots(a, b, p, nrow = 1),
           file.path(FIGURES, "figure4_signed_le.png"), 14.4, 4.0)
  invisible(0)
}
