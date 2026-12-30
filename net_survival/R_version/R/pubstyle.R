## One ggplot2 style for every figure in the R replication.
##
## The R counterpart of pubstyle.py, with the same publication settings:
##
##  * base font 12 pt, tick labels 11 pt, so labels stay legible when a
##    6-inch-wide figure is printed in a journal column;
##  * no figure titles -- the manuscript's caption does that job, and a title
##    duplicated inside the image reads badly in print.  What looks like a
##    title on each panel is the panel label, "(a) ...";
##  * 400 dpi PNG, above the 300 dpi most journals ask for;
##  * the same colour-blind-safe palette, which also separates in greyscale.
##
## Every figure script uses `save_fig()` from here and nothing else, so the
## look is defined in exactly one place.

suppressPackageStartupMessages({
  library(ggplot2)
  library(patchwork)
})

## Okabe-Ito, reordered so the first two are the ones used most (the two
## members of a compared pair) and are far apart in lightness as well as hue.
BLUE       <- "#0072B2"
VERMILLION <- "#D55E00"
GREEN      <- "#009E73"
PURPLE     <- "#CC79A7"
GOLD       <- "#E69F00"
CYAN       <- "#56B4E9"
SERIES     <- c(BLUE, VERMILLION, GREEN, PURPLE, GOLD, CYAN)

## Diverging pair for "which population is ahead" shading.
AHEAD  <- BLUE
BEHIND <- VERMILLION

INK      <- "#1a1a1a"
INK_SOFT <- "#4d4d4d"
GRID     <- "#d9d9d9"
RULE     <- "#8c8c8c"

DPI <- 400

## Arial if the system has it, as pubstyle.py asks for; otherwise whatever the
## device calls "sans", which is the same fallback chain matplotlib walks.
FONT <- local({
  fonts <- tryCatch(systemfonts::system_fonts()$family, error = function(e) character(0))
  if ("Arial" %in% fonts) "Arial" else
    if ("Helvetica" %in% fonts) "Helvetica" else "sans"
})

theme_pub <- function(base_size = 12, grid_axis = "y") {
  th <- theme_bw(base_size = base_size, base_family = FONT) +
    theme(
      plot.background = element_rect(fill = "white", colour = NA),
      panel.background = element_rect(fill = "white", colour = NA),
      panel.border = element_blank(),
      axis.line = element_line(colour = INK_SOFT, linewidth = 0.32),
      axis.text = element_text(size = base_size - 1, colour = INK_SOFT),
      axis.title = element_text(size = base_size, colour = INK),
      axis.ticks = element_line(colour = INK_SOFT, linewidth = 0.32),
      text = element_text(colour = INK),
      plot.title = element_text(size = base_size, colour = INK, hjust = 0,
                                margin = margin(b = 7)),
      plot.title.position = "plot",
      legend.background = element_blank(),
      legend.key = element_blank(),
      legend.title = element_blank(),
      legend.text = element_text(size = base_size - 1),
      legend.margin = margin(0, 0, 0, 0),
      panel.grid.minor = element_blank(),
      panel.grid.major = element_line(colour = GRID, linewidth = 0.25))
  if (grid_axis == "y") th <- th + theme(panel.grid.major.x = element_blank())
  else if (grid_axis == "x") th <- th + theme(panel.grid.major.y = element_blank())
  else if (grid_axis == "none") th <- th + theme(panel.grid.major = element_blank())
  th
}

## Label a panel "(a)", "(b)", ... in the journal's usual style.
panel_title <- function(letter, text = "")
  ggtitle(trimws(sprintf("(%s) %s", letter, text)))

## An annotation block in axis-fraction coordinates, matching matplotlib's
## ax.text(..., transform=ax.transAxes).
annotate_corner <- function(x, y, label, hjust = 0, vjust = 1, size = 10 / .pt,
                            colour = INK_SOFT) {
  annotate("text", x = -Inf, y = Inf, label = label, hjust = hjust,
           vjust = vjust, size = size, colour = colour, family = FONT,
           lineheight = 1.5)
}

## Write the figure and report the path, so runs are self-documenting.
save_fig <- function(plot, path, width, height) {
  dir.create(dirname(path), showWarnings = FALSE, recursive = TRUE)
  if (requireNamespace("ragg", quietly = TRUE)) {
    ragg::agg_png(path, width = width, height = height, units = "in",
                  res = DPI, background = "white")
  } else {
    grDevices::png(path, width = width, height = height, units = "in",
                   res = DPI, bg = "white", type = "cairo")
  }
  print(plot)
  grDevices::dev.off()
  cat(sprintf("  figure -> %s\n", path))
  invisible(path)
}
