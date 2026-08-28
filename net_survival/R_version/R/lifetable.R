## Life-table maths, survivorship crossovers Z(x), and the W1 / e0 identity.
##
## The R counterpart of lib/lifetable.py.  Nothing here touches the file system
## or a graphics device.
##
## Notation
## --------
## For a population with survivorship l(x) normalised to l(0) = 1:
##   cumulative hazard      H(x) = -log l(x)
##   age-at-death density   d(x) = l(x) - l(x+1)
##   life expectancy        e_0  = sum_{x>=1} l(x) + 0.5
##
## For two populations A and B the crossover indicator is
##   Z(x) = H_A(x) - H_B(x) = -log(l_A(x) / l_B(x)),
## negative exactly where l_A(x) > l_B(x), so every sign change of Z is a
## crossover of the two survivorship curves.  With P and N the positive and
## negative parts of l_A - l_B,
##   W1 = P + N,   e0_A - e0_B = P - N,   W1 = (e0_A - e0_B) + 2 min(P, N),
## so 2 min(P, N) is exactly what the Wasserstein distance holds beyond the
## life-expectancy gap, and it vanishes iff the curves never cross.
##
## Everything below works on *matrices* of curves, one row per pair, so that
## 69,000 comparisons are a handful of vectorised operations, not a loop.

## Curves below this value are treated as exhausted and excluded from the
## log-ratio Z(x): the observed age-at-death distributions of the population
## framework reach zero once the deaths run out and undershoot to -1e-16 in
## floating point, which an unfloored log-ratio turns into sign changes.
TAIL_FLOOR <- 1e-9


# --------------------------------------------------------------------------
# Basic life-table construction
# --------------------------------------------------------------------------

## Cumulative product and sum in plain double precision.
##
## R's own cumprod() and cumsum() accumulate in long double and round to double
## only on output, which numpy does not.  The two therefore disagree by an ulp
## after a hundred multiplications, and that is not always harmless here: a
## crossing is a sign change of Z(x) with no tolerance, so where two
## populations share a death probability at some age -- common, because the
## published qx are rounded -- an ulp decides between Z(x) = 0 exactly and
## Z(x) = 1e-16, and so between no crossing and a crossing.  Accumulating in
## double keeps the R and the Python count of crossings identical rather than
## different by a few hundredths of a percentage point.  See
## comparison/NOTES.md.
dcumprod <- function(x) {
  out <- numeric(length(x))
  running <- 1
  for (i in seq_along(x)) { running <- running * x[i]; out[i] <- running }
  out
}

dcumsum <- function(x) {
  out <- numeric(length(x))
  running <- 0
  for (i in seq_along(x)) { running <- running + x[i]; out[i] <- running }
  out
}

## Row sums by numpy's pairwise summation.
##
## The same story as dcumprod above, one level up.  R's rowSums() accumulates
## in long double, numpy's sum() adds in double but in a pairwise tree, and the
## two land an ulp apart.  That matters in one place: the observed
## age-at-death distributions are normalised by their row total, so an ulp in
## the total puts the exhausted tail of Gbar at +1e-16 instead of -1e-16, which
## flips `a_dominates` -- a strict test that one curve is never below the other
## -- on hundreds of pairs where the two curves have long since run out of
## mass.  Reproducing numpy's tree here keeps that column comparable.
##
## This is numpy's pairwise_sum: below eight elements a plain loop; up to a
## block of 128 an eight-accumulator unrolled loop summed as a tree; above
## that, split in half on a multiple of eight and recurse.
np_row_sum <- function(m) {
  n <- ncol(m)
  if (n == 0) return(numeric(nrow(m)))
  if (n < 8) {
    s <- numeric(nrow(m))
    for (j in seq_len(n)) s <- s + m[, j]
    return(s)
  }
  if (n <= 128) {
    r <- lapply(1:8, function(k) m[, k])
    ci <- 8L                             # 0-based index of the next block
    lim <- n - (n %% 8L)
    while (ci < lim) {
      for (k in 0:7) r[[k + 1L]] <- r[[k + 1L]] + m[, ci + k + 1L]
      ci <- ci + 8L
    }
    res <- ((r[[1]] + r[[2]]) + (r[[3]] + r[[4]])) +
           ((r[[5]] + r[[6]]) + (r[[7]] + r[[8]]))
    while (ci < n) { res <- res + m[, ci + 1L]; ci <- ci + 1L }
    return(res)
  }
  n2 <- n %/% 2L
  n2 <- n2 - (n2 %% 8L)
  np_row_sum(m[, seq_len(n2), drop = FALSE]) +
    np_row_sum(m[, (n2 + 1L):n, drop = FALSE])
}

## Row-wise versions, vectorised across rows: one pass over the columns.
row_cumprod <- function(m) {
  out <- matrix(0, nrow(m), ncol(m))
  running <- rep(1, nrow(m))
  for (j in seq_len(ncol(m))) { running <- running * m[, j]; out[, j] <- running }
  out
}

row_cumsum <- function(m) {
  out <- matrix(0, nrow(m), ncol(m))
  running <- numeric(nrow(m))
  for (j in seq_len(ncol(m))) { running <- running + m[, j]; out[, j] <- running }
  out
}

## Survivorship l(x) with radix 1 from single-age death probabilities.
lx_from_qx <- function(qx) c(1, dcumprod(1 - qx)[-length(qx)])

## Age-at-death distribution from survivorship, normalised to sum to 1.
dx_from_lx <- function(lx) {
  dx <- c(-diff(lx), lx[length(lx)])
  total <- sum(dx)
  if (total > 0) dx / total else dx
}

## Row-wise dx_from_lx for a matrix of curves.
dx_from_lx_matrix <- function(lx) {
  n <- ncol(lx)
  dx <- cbind(lx[, -n, drop = FALSE] - lx[, -1, drop = FALSE], lx[, n])
  dx / np_row_sum(dx)
}


# --------------------------------------------------------------------------
# Quadrature weights
# --------------------------------------------------------------------------

## Weights cw such that e_x = ages[1] + sum(cw * l).  Because the same weights
## are applied to l_A, l_B and |l_A - l_B|, the W1 identity holds for any
## non-negative choice; the rule only fixes what the numbers mean.
##
##   "lifetable"  trapezoid rule over the age grid, i.e. cw = (0.5, 1, 1, ...)
##                on a single-year grid, so e_0 = sum_{x>=1} l(x) + 0.5.
##   "grid"       exact for point masses sitting *on* the grid points, which is
##                how the abridged cause-of-death data is represented; the
##                open-ended last group gets no weight.
##
## `terminal` closes an open-ended last age group: its survivors live on
## average a = 1/m(omega+) further years, so the last weight becomes
## 0.5 * width + a.  It has to be common to both members of a pair, or the
## identity breaks.
age_weights <- function(ages, rule = "lifetable", terminal = NULL) {
  ages <- as.numeric(ages)
  n <- length(ages)
  if (n < 2) return(rep(0, n))
  widths <- diff(ages)
  if (rule == "grid") {
    cw <- c(0, widths)
    if (!is.null(terminal)) cw[n] <- as.numeric(terminal)
    return(cw)
  }
  if (rule == "lifetable") {
    padded <- c(widths, widths[length(widths)])
    cw <- 0.5 * (c(0, widths) + padded)
    cw[1] <- 0.5 * widths[1]
    if (!is.null(terminal)) cw[n] <- 0.5 * widths[length(widths)] + as.numeric(terminal)
    return(cw)
  }
  stop(sprintf("unknown weight rule '%s'", rule))
}


# --------------------------------------------------------------------------
# Z(x) and its sign changes, vectorised over pairs
# --------------------------------------------------------------------------

## Z(x) = -log(l_A / l_B) for a whole block of pairs at once.  Ages where
## either curve has fallen to `min_lx` or below come back as NA.
cumulative_hazard_difference <- function(la, lb, min_lx = TAIL_FLOOR) {
  valid <- (la > min_lx) & (lb > min_lx)
  Z <- matrix(NA_real_, nrow(la), ncol(la))
  Z[valid] <- log(lb[valid]) - log(la[valid])
  Z
}

## Sign changes of Z(x), one row per pair.
##
## A crossing is recorded at the first age carrying the new sign; ages with
## |Z| <= tol count as zero and are skipped, so a curve that touches the other
## and bounces back is not counted twice.  Returns a logical matrix marking
## those ages, which is all the callers need: the count, the first and last
## age, and the run of constant sign every age belongs to all follow from it.
crossing_matrix <- function(Z, tol = 0) {
  s <- sign(Z)
  s[!is.finite(Z) | abs(Z) <= tol] <- 0
  s[is.na(s)] <- 0
  n <- nrow(s); m <- ncol(s)
  cross <- matrix(FALSE, n, m)
  prev <- rep(0, n)                      # last non-zero sign seen so far
  for (j in seq_len(m)) {
    sj <- s[, j]
    hit <- sj != 0
    cross[, j] <- hit & prev != 0 & sj != prev
    prev[hit] <- sj[hit]
  }
  cross
}


# --------------------------------------------------------------------------
# Distributional distances used alongside W1
# --------------------------------------------------------------------------

## Kullback-Leibler divergence, clipped away from zero.  scipy.stats.entropy
## renormalises both arguments after clipping, which is reproduced here.
kl_divergence_matrix <- function(da, db, eps = 1e-12) {
  pa <- pmin(pmax(da, eps), 1)
  pb <- pmin(pmax(db, eps), 1)
  pa <- pa / np_row_sum(pa)
  pb <- pb / np_row_sum(pb)
  np_row_sum(pa * log(pa / pb))
}

## One minus the overlap of the two age-at-death distributions.
jaccard_distance_matrix <- function(da, db) {
  num <- np_row_sum(pmin(da, db))
  den <- np_row_sum(pmax(da, db))
  ifelse(den == 0, 0, 1 - num / den)
}


# --------------------------------------------------------------------------
# The pairwise comparison
# --------------------------------------------------------------------------

## Ages are integers on a single-year grid but midpoints (e.g. 62.5) on the
## abridged grid of the two-dimensional analysis; print whichever came in.
fmt_age <- function(x) {
  ifelse(x == round(x), formatC(x, format = "d"),
         formatC(x, format = "g", digits = 15))
}

## Compare two blocks of survivorship curves row by row.
##
## `la` and `lb` are (n_pairs x n_ages) matrices; the result is a data.table
## with one row per pair and the same columns compare_survival() produces in
## lifetable.py, each with `suffix` appended.
##
## `start_age` runs the variant that assumes no mortality below that age.  It
## is implemented by conditioning on survival to it and renormalising, which is
## equivalent to setting q(x) = 0 below: l(x) is then 1 there, so those ages
## contribute nothing to any difference.
compare_survival <- function(ages, la, lb, start_age = 0, suffix = "",
                             weight_rule = "lifetable", terminal = NULL,
                             min_lx = TAIL_FLOOR, tol = 0,
                             with_distances = TRUE) {
  ages <- as.numeric(ages)
  keep <- ages >= start_age
  if (!any(keep)) return(NULL)
  ages_r <- ages[keep]
  la <- la[, keep, drop = FALSE]
  lb <- lb[, keep, drop = FALSE]
  la <- la / la[, 1]
  lb <- lb / lb[, 1]

  cw <- age_weights(ages_r, weight_rule, terminal = terminal)
  gap <- sweep(la - lb, 2, cw, "*")
  P <- rowSums(pmax(gap, 0))
  N <- rowSums(pmax(-gap, 0))
  ex_a <- as.vector(la %*% cw)
  ex_b <- as.vector(lb %*% cw)
  ex_diff <- P - N                      # == sum(cw * (la - lb)) == ex_a - ex_b
  W1 <- P + N                           # == sum(cw * |la - lb|)
  min_PN <- pmin(P, N)

  Z <- cumulative_hazard_difference(la, lb, min_lx = min_lx)
  cross <- crossing_matrix(Z, tol = tol)
  n_cross <- rowSums(cross)

  ## The runs of constant sign the crossings cut the age range into: the run
  ## index of every age, then what each run is worth in years.  Psi is the
  ## inverse Simpson index of those masses, Lambda = 2 min(P,N) / W1.
  segment <- matrixStats_rowCumsums(cross)
  abs_gap <- abs(gap)
  sq_share <- numeric(nrow(la))
  max_mass <- numeric(nrow(la))
  for (r in seq_len(max(n_cross) + 1L) - 1L) {
    mass <- rowSums(abs_gap * (segment == r))
    sq_share <- sq_share + mass^2
    max_mass <- pmax(max_mass, mass)
  }
  regimes <- ifelse(W1 > 0, W1^2 / sq_share, 1)
  theta_max <- ifelse(W1 > 0, max_mass / W1, 1)

  first_age <- first_true_age(cross, ages_r)
  last_age <- last_true_age(cross, ages_r)
  cross_ages <- if (any(cross)) {
    apply(cross, 1, function(r)
      if (any(r)) paste(fmt_age(ages_r[r]), collapse = ";") else "")
  } else rep("", nrow(cross))

  finite <- is.finite(Z)
  any_finite <- rowSums(finite) > 0
  Zf <- Z
  Zf[!finite] <- NA_real_
  Zmin <- suppressWarnings(apply(Zf, 1, min, na.rm = TRUE))
  Zmax <- suppressWarnings(apply(Zf, 1, max, na.rm = TRUE))
  Zmin[!any_finite] <- NA_real_
  Zmax[!any_finite] <- NA_real_
  last_valid <- last_true_age(finite, ages_r)

  out <- data.table::data.table(
    ex_A = ex_a, ex_B = ex_b, ex_diff = ex_diff,
    W1 = W1, P = P, N = N, min_PN = min_PN,
    W1_identity = ex_diff + 2 * min_PN,
    identity_residual = W1 - abs(ex_diff) - 2 * min_PN,
    n_crossings = as.integer(n_cross),
    has_crossing = n_cross > 0,
    advantage_regimes = regimes,
    reversal_share = ifelse(W1 > 0, 2 * min_PN / W1, 0),
    minor_segment_share = 1 - theta_max,
    first_crossing_age = first_age,
    last_crossing_age = last_age,
    crossing_ages = cross_ages,
    a_dominates = rowSums(gap < 0) == 0,
    Z_min = Zmin, Z_max = Zmax,
    last_valid_age = last_valid
  )

  if (with_distances && start_age == 0) {
    da <- dx_from_lx_matrix(la)
    db <- dx_from_lx_matrix(lb)
    out[, KL := kl_divergence_matrix(da, db)]
    out[, Jaccard := jaccard_distance_matrix(da, db)]
  }
  if (nzchar(suffix)) data.table::setnames(out, paste0(names(out), suffix))
  out[]
}

## Row-wise cumulative sum of a logical matrix, giving each age the index of
## the run of constant sign it belongs to.
matrixStats_rowCumsums <- function(m) {
  out <- matrix(0L, nrow(m), ncol(m))
  running <- integer(nrow(m))
  for (j in seq_len(ncol(m))) {
    running <- running + as.integer(m[, j])
    out[, j] <- running
  }
  out
}

## Age at the first / last TRUE of each row, NA where the row is all FALSE.
first_true_age <- function(m, ages) {
  hit <- rowSums(m) > 0
  idx <- max.col(m, ties.method = "first")
  out <- rep(NA_real_, nrow(m))
  out[hit] <- ages[idx[hit]]
  out
}

last_true_age <- function(m, ages) {
  hit <- rowSums(m) > 0
  idx <- ncol(m) + 1L - max.col(m[, ncol(m):1, drop = FALSE], ties.method = "first")
  out <- rep(NA_real_, nrow(m))
  out[hit] <- ages[idx[hit]]
  out
}

## Run compare_survival for several starting ages at once, with A the
## longer-lived population at the lowest starting age -- the convention the
## W1 identity assumes.  `swapped` says whether the two were exchanged.
##
## The ranking can still differ at a higher starting age (a population may have
## the higher e_0 but the lower e_30), in which case W1_identity_30 will not
## reproduce W1_30.  That is a genuine finding, not a bug.
compare_pair_block <- function(ages, la, lb, start_ages = c(0, 30),
                               weight_rule = "lifetable", terminal = NULL, ...) {
  cw <- age_weights(ages, weight_rule, terminal = terminal)
  swapped <- as.vector(lb %*% cw) > as.vector(la %*% cw)
  if (any(swapped)) {
    tmp <- la[swapped, , drop = FALSE]
    la[swapped, ] <- lb[swapped, , drop = FALSE]
    lb[swapped, ] <- tmp
  }
  parts <- lapply(start_ages, function(s)
    compare_survival(ages, la, lb, start_age = s,
                     suffix = if (s == 0) "" else paste0("_", s),
                     weight_rule = weight_rule, terminal = terminal, ...))
  cbind(data.table::data.table(swapped = swapped), do.call(cbind, parts))
}


# --------------------------------------------------------------------------
# Building survivorship curves in bulk from a tidy table
# --------------------------------------------------------------------------

## Turn a tidy life-table table into one survivorship curve per series.
##
## Returns a list with `index` (a data.table of Country/Sex/Year, sorted the
## way Python's pivot_table sorts it), `ages` and `lx`, an (n_series x n_ages)
## matrix with l(0) = 1 in every row.  Series that do not cover the full age
## grid are dropped.
survivorship_matrix <- function(dt, value_col = "qx",
                                index_cols = c("Country", "Sex", "Year"),
                                age_col = "Age", max_age = NULL) {
  if (!is.null(max_age)) dt <- dt[get(age_col) <= max_age]
  wide <- data.table::dcast(dt, stats::as.formula(
    paste(paste(index_cols, collapse = " + "), "~", age_col)),
    value.var = value_col, fun.aggregate = mean)
  data.table::setorderv(wide, index_cols)
  age_names <- setdiff(names(wide), index_cols)
  ages <- as.numeric(age_names)
  ord <- order(ages)
  ages <- ages[ord]
  qx <- as.matrix(wide[, age_names[ord], with = FALSE])
  complete <- rowSums(is.na(qx)) == 0
  qx <- qx[complete, , drop = FALSE]
  index <- wide[complete, index_cols, with = FALSE]
  n <- ncol(qx)
  lx <- cbind(1, row_cumprod(1 - qx)[, -n, drop = FALSE])
  list(index = index, ages = ages, lx = lx)
}

## Same, but from observed death counts: each row becomes
## Gbar(x) = P(age at death >= x) of the real N(x) * m(x) distribution.
##
## Gbar is a complementary CDF, not a survivorship function, so Z(x) on these
## curves is a monotone re-expression of the gap between them rather than a
## difference of cumulative hazards.  Its *sign changes* are still exactly the
## crossings that decide whether W1 equals the gap in mean age at death.
observed_survival_matrix <- function(dt, value_col = "Deaths",
                                     index_cols = c("Country", "Sex", "Year"),
                                     age_col = "Age", max_age = NULL) {
  dt <- data.table::copy(dt)
  if (!is.null(max_age)) dt[, (age_col) := pmin(get(age_col), max_age)]
  wide <- data.table::dcast(dt, stats::as.formula(
    paste(paste(index_cols, collapse = " + "), "~", age_col)),
    value.var = value_col, fun.aggregate = sum, fill = 0)
  data.table::setorderv(wide, index_cols)
  age_names <- setdiff(names(wide), index_cols)
  ages <- as.numeric(age_names)
  ord <- order(ages)
  ages <- ages[ord]
  counts <- as.matrix(wide[, age_names[ord], with = FALSE])
  counts[is.na(counts)] <- 0
  counts <- pmax(counts, 0)
  totals <- np_row_sum(counts)
  keep <- totals > 0
  counts <- counts[keep, , drop = FALSE]
  f <- counts / np_row_sum(counts)
  n <- ncol(f)
  G <- 1 - cbind(0, row_cumsum(f)[, -n, drop = FALSE])
  list(index = wide[keep, index_cols, with = FALSE], ages = ages, lx = G)
}


# --------------------------------------------------------------------------
# Pair construction
# --------------------------------------------------------------------------

## All unordered pairs of rows of `index` that agree on `group_levels`,
## enumerated in the same order Python's itertools.combinations produces after
## sorting each bucket by `vary_level`.
pairs_within_group <- function(index, group_levels = c("Sex", "Year"),
                               vary_level = "Country") {
  idx <- data.table::copy(index)
  idx[, .row := .I]
  ## `by` without `keyby` keeps the groups in order of first appearance, which
  ## is the order Python's dict of buckets has them in; within a group the
  ## members are sorted by the varying level, ties broken by position.
  out <- idx[, {
    rows <- .row[order(get(vary_level), .row, method = "radix")]
    n <- length(rows)
    if (n < 2) list(ia = integer(0), ib = integer(0))
    else {
      ia <- rep(seq_len(n - 1), times = (n - 1):1)
      ib <- unlist(lapply(seq_len(n - 1), function(i) (i + 1):n), use.names = FALSE)
      list(ia = rows[ia], ib = rows[ib])
    }
  }, by = group_levels]
  as.matrix(out[, .(ia, ib)])
}

## Every combination of a series in `year_a` with one in `year_b`, matched on
## `within` (by default the sex).  Contains both same-population comparisons
## (the pure time trend) and different-population ones.
cross_year_pairs <- function(index, year_a, year_b, within = "Sex") {
  idx <- data.table::copy(index)
  idx[, .row := .I]
  a <- idx[Year == year_a]
  b <- idx[Year == year_b]
  data.table::setorderv(a, c(within, "Country"))
  data.table::setorderv(b, c(within, "Country"))
  pieces <- lapply(unique(a[[within]]), function(s) {
    ra <- a[get(within) == s, .row]
    rb <- b[get(within) == s, .row]
    if (!length(ra) || !length(rb)) return(NULL)
    cbind(ia = rep(ra, each = length(rb)), ib = rep(rb, times = length(ra)))
  })
  do.call(rbind, pieces)
}

## Compare every pair and collect the metrics into one table, in blocks so the
## matrices stay a sensible size.  The A/B labels already reflect the swap that
## puts the longer-lived population in A, so ex_diff is non-negative at the
## lowest starting age.
run_pairs <- function(index, ages, curves, pairs, start_ages = c(0, 30),
                      terminal = NULL, block = 8000, ...) {
  if (nrow(pairs) == 0) return(data.table::data.table())
  names_idx <- names(index)
  chunks <- split(seq_len(nrow(pairs)),
                  ceiling(seq_len(nrow(pairs)) / block))
  out <- vector("list", length(chunks))
  for (k in seq_along(chunks)) {
    rows <- chunks[[k]]
    ia <- pairs[rows, 1]
    ib <- pairs[rows, 2]
    res <- compare_pair_block(ages, curves[ia, , drop = FALSE],
                              curves[ib, , drop = FALSE],
                              start_ages = start_ages, terminal = terminal, ...)
    swapped <- res$swapped
    res[, swapped := NULL]
    key_a <- index[ia]
    key_b <- index[ib]
    if (any(swapped)) {
      tmp <- key_a[swapped]
      key_a[swapped] <- key_b[swapped]
      key_b[swapped] <- tmp
    }
    data.table::setnames(key_a, paste0(names_idx, "_A"))
    data.table::setnames(key_b, paste0(names_idx, "_B"))
    piece <- cbind(key_a, key_b, res)
    if (!is.null(terminal)) piece[, terminal_a := as.numeric(terminal)]
    out[[k]] <- piece
    if (length(chunks) > 1 && k %% 5 == 0)
      cat(sprintf("    %s pairs\n", format(max(rows), big.mark = ",")))
  }
  data.table::rbindlist(out)
}

## Collapse the A/B key columns that are equal by construction: a comparison of
## two countries in the same year and sex carries Year_A == Year_B, and those
## fold back into a single Year column at the front.
tidy_pair_frame <- function(dt) {
  dt <- data.table::copy(dt)
  keys <- character(0)
  for (col_a in grep("_A$", names(dt), value = TRUE)) {
    name <- sub("_A$", "", col_a)
    col_b <- paste0(name, "_B")
    if (!(col_b %in% names(dt))) next
    if (identical(dt[[col_a]], dt[[col_b]])) {
      dt[, (name) := dt[[col_a]]]
      dt[, (c(col_a, col_b)) := NULL]
      keys <- c(keys, name)
    } else {
      keys <- c(keys, col_a, col_b)
    }
  }
  data.table::setcolorder(dt, c(keys, setdiff(names(dt), keys)))
  dt[]
}
