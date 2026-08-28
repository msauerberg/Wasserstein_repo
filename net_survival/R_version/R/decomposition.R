## Decomposing the distance between two age-at-death distributions.
##
## The R counterpart of lib/analysis_decomposition.py.  Two decompositions
## answer "what is the distance made of" in different currencies.
##
## **W1: shift versus dispersion.**  Writing delta(p) = Q_A(p) - Q_B(p), W1 is
## the integral of |delta|.  Pair each level p with its mirror 1 - p.  Where
## delta(p) and delta(1-p) have the same sign, both tails have moved the same
## way and the common part is a pure *shift*; where they have opposite signs,
## the tails have moved apart or together, which is *dispersion*.  The two add
## up to W1 exactly.
##
## This is computed with the published reference implementation in
## functions_reference.R -- `wd_discrete`, the summation form for discrete
## distributions of Supplement S4.1 of
## https://github.com/resinj/replication_SD-Decomp -- rather than with a second
## implementation of our own.  That makes the R version an independent check of
## the Python one rather than a translation of it.
##
## **W2 squared: location, size and shape.**  Following the waddR formulation,
## with d^2 = int |Q_A(u) - Q_B(u)|^2 du,
##
##   d^2 = (mu_A - mu_B)^2 + (sigma_A - sigma_B)^2 + 2 sigma_A sigma_B (1 - rho)
##         '--- location ---'  '------ size ------'  '------- shape -------'
##
## where rho is the Pearson correlation of the quantile-quantile plot.
##
## The two do not agree and are not meant to: W1 integrates |delta|, W2^2
## integrates delta^2, so a year of difference far out in a tail counts for
## much more than a year near the middle.

W1_PARTS <- c("shift", "dispersion")
W2_PARTS <- c("location", "size", "shape")

DEFAULT_PERIODS   <- list(c(1960, 1980), c(1980, 2000), c(2000, 2019))
DEFAULT_YEARS     <- c(1960, 1980, 2000, 2019)
DEFAULT_SEX_YEARS <- c(1960, 1970, 1980, 1990, 2000, 2010)


## Quantile function Q(p) = min{x : F(x) >= p} of a discrete distribution.
## Both decompositions work on the quantile function rather than on the
## density, because that is where the Wasserstein distance is an integral of a
## plain difference.
quantiles_at <- function(dx, ages, levels) {
  F <- dcumsum(dx)
  F[length(F)] <- max(F[length(F)], 1)
  idx <- findInterval(levels, F, left.open = TRUE) + 1L
  ages[pmin(pmax(idx, 1L), length(ages))]
}


## Split W1 into shift and dispersion with the reference implementation.
##
## `wd_discrete` wants the quantiles and the levels at which the quantile
## function jumps, so the age grid goes in as the quantiles and the interior
## points of cumsum(dx) as the levels.  Support points carrying no mass are
## dropped first: a repeated level is an age the quantile function never
## returns, and a zero-width step is not something stepfun() can represent.
w1_shift_dispersion <- function(dx_a, dx_b, ages) {
  ka <- dx_a > 0
  kb <- dx_b > 0
  qa <- ages[ka]
  qb <- ages[kb]
  lv_a <- utils::head(dcumsum(dx_a[ka]), -1)
  lv_b <- utils::head(dcumsum(dx_b[kb]), -1)

  parts <- wd_discrete(qa, qb, lv_a, lv_b, return_decomp = TRUE)
  w1 <- wd_discrete(qa, qb, lv_a, lv_b, return_decomp = FALSE)

  shift_pos <- parts[1]; shift_neg <- parts[2]
  disp_pos  <- parts[3]; disp_neg  <- parts[4]
  shift <- shift_pos + shift_neg
  dispersion <- disp_pos + disp_neg
  list(W1_quantile = w1,
       shift = shift, shift_pos = shift_pos, shift_neg = shift_neg,
       dispersion = dispersion, disp_pos = disp_pos, disp_neg = disp_neg,
       shift_share = if (w1 > 0) shift / w1 else NA_real_,
       dispersion_share = if (w1 > 0) dispersion / w1 else NA_real_,
       W1_residual = w1 - shift - dispersion)
}


## Split the squared 2-Wasserstein distance into location, size and shape.
##
## The quantile functions are evaluated at `n_levels` equidistant levels
## (k - 0.5) / n_levels, as waddR does with 1000 levels; the identity then
## holds exactly for the discretised moments.
w2_squared_decomposition <- function(dx_a, dx_b, ages, n_levels = 1000) {
  levels <- (seq_len(n_levels) - 0.5) / n_levels
  qa <- quantiles_at(dx_a, ages, levels)
  qb <- quantiles_at(dx_b, ages, levels)

  d2 <- mean((qa - qb)^2)
  mu_a <- mean(qa); mu_b <- mean(qb)
  ## Population standard deviation, matching numpy's default ddof = 0.
  sd_a <- sqrt(mean((qa - mu_a)^2))
  sd_b <- sqrt(mean((qb - mu_b)^2))
  rho <- if (sd_a > 0 && sd_b > 0) stats::cor(qa, qb) else NA_real_

  location <- (mu_a - mu_b)^2
  size <- (sd_a - sd_b)^2
  shape <- if (is.finite(rho)) 2 * sd_a * sd_b * (1 - rho) else NA_real_
  total <- location + size + shape

  list(W2_squared = d2, W2 = sqrt(d2),
       mean_A = mu_a, mean_B = mu_b, sd_A = sd_a, sd_B = sd_b, rho_qq = rho,
       location = location, size = size, shape = shape,
       location_share = if (d2 > 0) location / d2 else NA_real_,
       size_share = if (d2 > 0) size / d2 else NA_real_,
       shape_share = if (d2 > 0) shape / d2 else NA_real_,
       W2_squared_residual = d2 - total)
}


## Both decompositions for one pair, with A the longer-lived population, so
## that delta_e0 >= 0.
decompose_pair <- function(ages, lx_a, lx_b, n_levels = 1000) {
  swapped <- sum(lx_b[-1]) > sum(lx_a[-1])
  if (swapped) { tmp <- lx_a; lx_a <- lx_b; lx_b <- tmp }

  e0_a <- sum(lx_a[-1]) + 0.5
  e0_b <- sum(lx_b[-1]) + 0.5
  dx_a <- dx_from_lx(lx_a)
  dx_b <- dx_from_lx(lx_b)

  c(list(swapped = swapped, e0_A = e0_a, e0_B = e0_b, delta_e0 = e0_a - e0_b,
         ## Exact W1: the area between the two survivorship curves.
         W1 = sum(abs(lx_a - lx_b))),
    w1_shift_dispersion(dx_a, dx_b, ages),
    w2_squared_decomposition(dx_a, dx_b, ages, n_levels = n_levels))
}


# --------------------------------------------------------------------------
# The three comparison sets
# --------------------------------------------------------------------------

## The same country and sex at two dates: mortality improvement.
decomp_within_country <- function(index, ages, lx, periods, n_levels) {
  key <- paste(index$Country, index$Sex, index$Year, sep = "\r")
  records <- list()
  for (period in periods) {
    year_from <- period[1]; year_to <- period[2]
    label <- paste0(year_from, "-", year_to)
    for (i in seq_len(nrow(index))) {
      if (index$Year[i] != year_from) next
      other <- match(paste(index$Country[i], index$Sex[i], year_to, sep = "\r"), key)
      if (is.na(other)) next
      res <- decompose_pair(ages, lx[i, ], lx[other, ], n_levels)
      ## A is the longer-lived member of the pair.  The curves went in as
      ## (early, late), so `swapped` means the later year won and A is the
      ## later year; without a swap A is the earlier one.  Label them that way
      ## round, so Year_A always names the year e0_A belongs to.
      records[[length(records) + 1L]] <- c(
        list(comparison = "within country over time", Period = label,
             Country = index$Country[i], Sex = index$Sex[i],
             Year_A = if (res$swapped) year_to else year_from,
             Year_B = if (res$swapped) year_from else year_to),
        res)
    }
  }
  data.table::rbindlist(records)
}

## All country pairs within a year and sex.
decomp_between_countries <- function(index, ages, lx, years, n_levels) {
  rows <- which(index$Year %in% years)
  if (!length(rows)) return(data.table::data.table())
  sub <- index[rows]
  pairs <- pairs_within_group(sub)
  records <- vector("list", nrow(pairs))
  for (k in seq_len(nrow(pairs))) {
    ra <- rows[pairs[k, 1]]
    rb <- rows[pairs[k, 2]]
    res <- decompose_pair(ages, lx[ra, ], lx[rb, ], n_levels)
    a <- ra; b <- rb
    if (res$swapped) { a <- rb; b <- ra }
    records[[k]] <- c(
      list(comparison = "between countries",
           Country_A = index$Country[a], Country_B = index$Country[b],
           Sex = index$Sex[a], Year = index$Year[a]),
      res)
  }
  data.table::rbindlist(records)
}

## Women against men in the same country and year.
decomp_sex_gap <- function(index, ages, lx, years, n_levels) {
  key <- paste(index$Country, index$Sex, index$Year, sep = "\r")
  records <- list()
  for (i in seq_len(nrow(index))) {
    if (index$Sex[i] != "Women" || !(index$Year[i] %in% years)) next
    male <- match(paste(index$Country[i], "Men", index$Year[i], sep = "\r"), key)
    if (is.na(male)) next
    res <- decompose_pair(ages, lx[i, ], lx[male, ], n_levels)
    records[[length(records) + 1L]] <- c(
      list(comparison = "women vs men", Country = index$Country[i],
           Year = index$Year[i],
           longer_lived = if (res$swapped) "Men" else "Women"),
      res)
  }
  data.table::rbindlist(records)
}


# --------------------------------------------------------------------------
# Summaries
# --------------------------------------------------------------------------

## Mean absolute components and mean relative shares, per group.
share_summary <- function(dt, group_cols) {
  if (nrow(dt) == 0) return(data.table::data.table())
  parts <- c(W1_PARTS, W2_PARTS)
  out <- dt[, c(list(n_pairs = .N,
                     mean_delta_e0 = mean(delta_e0),
                     mean_W1 = mean(W1),
                     mean_W2 = mean(W2),
                     mean_W2_squared = mean(W2_squared),
                     mean_rho_qq = mean(rho_qq)),
                stats::setNames(lapply(parts, function(p) mean(.SD[[p]])),
                                paste0("mean_", parts)),
                stats::setNames(lapply(parts, function(p)
                  100 * mean(.SD[[paste0(p, "_share")]])),
                  paste0("share_", parts, "_pct"))),
            keyby = group_cols, .SDcols = c(parts, paste0(parts, "_share"))]
  out
}

## Both decompositions must reproduce their distance exactly.
decomposition_identity_check <- function(frames) {
  rows <- list()
  for (name in names(frames)) {
    df <- frames[[name]]
    if (nrow(df) == 0) next
    rows[[length(rows) + 1L]] <- list(
      comparison = name, n_pairs = nrow(df),
      max_abs_W1_residual = max(abs(df$W1_residual)),
      max_abs_W2sq_residual = max(abs(df$W2_squared_residual)),
      ## The quantile integral must also match the area between the l(x)
      ## curves, which is how the rest of the analysis computes W1.
      max_abs_W1_route_gap = max(abs(df$W1_quantile - df$W1)))
  }
  data.table::rbindlist(rows)
}
