## The Wasserstein distance as a sign-weighted life expectancy gap.
##
## The R counterpart of src/signed_le.py and src/analysis_signed_le.py, written
## from the formulas in the paper (Results 2 to 4 and Appendix B).  Everything
## works on matrices with one pair per row.
##
## With survivorship l on the age grid, weights w and hazard increments
## h_j = ln l_j - ln l_{j+1}, the contribution of interval j is the line integral
##
##   C_j = int_0^1 (d f / d h_j) (d h_j / d tau) d tau,   h(tau) = h_B (h_A/h_B)^tau,
##
## where f is a weighted life expectancy and
##   -d W1  / d h_j = sum_{y>j} w_y sigma_y l_y
##   -d e_0 / d h_j = sum_{y>j} w_y l_y.
## Increments that are zero in one of the two populations move linearly instead.
##
## Life disparity is sum_y w_y l_y H_y with H = -ln l; with the sign pattern as an
## additional factor it is the signed life disparity of Result 4.

SIGNED_NODES   <- 20
SIGNED_BANDS   <- c(-Inf, 0, 14, 39, 59, 79, Inf)
SIGNED_LABELS  <- c("0", "1-14", "15-39", "40-59", "60-79", "80+")

SIGNED_EXAMPLES <- list(
  list("Japan vs USA, women 2019", c("JPN", "Women", 2019), c("USA", "Women", 2019)),
  list("England & Wales vs Iceland, 1849", c("GBRCENW", "Both", 1849), c("ISL", "Both", 1849)),
  list("Australia vs Latvia, men 2019", c("AUS", "Men", 2019), c("LVA", "Men", 2019)),
  list("USA vs Czechia, men 2019", c("USA", "Men", 2019), c("CZE", "Men", 2019)),
  list("Spain vs Korea, men 2019", c("ESP", "Men", 2019), c("KOR", "Men", 2019)))

## Nodes and weights of Gauss-Legendre quadrature on [0, 1] (Golub-Welsch).
gauss_legendre <- function(n) {
  k <- seq_len(n - 1)
  J <- matrix(0, n, n)
  J[cbind(k, k + 1)] <- J[cbind(k + 1, k)] <- k / sqrt(4 * k^2 - 1)
  e <- eigen(J, symmetric = TRUE)
  list(t = (e$values + 1) / 2, v = e$vectors[1, ]^2)
}

row_cumsums <- function(m) {
  for (j in seq_len(ncol(m))[-1]) m[, j] <- m[, j] + m[, j - 1]
  m
}

## sum_{y>j} g_y for every interval j.
tail_after <- function(g) {
  n <- ncol(g)
  row_cumsums(g[, n:1, drop = FALSE])[, (n - 1):1, drop = FALSE]
}

## sgn(l_A - l_B); ages where the curves touch take the sign of the next age at
## which they differ, so the common start l(0) = 1 is not a crossing.
sign_pattern <- function(la, lb) {
  s <- sign(la - lb)
  for (j in rev(seq_len(ncol(s) - 1))) {
    z <- s[, j] == 0
    s[z, j] <- s[z, j + 1]
  }
  s[s == 0] <- 1
  s
}

## Life disparity of every row of l, signed if a sign pattern s is given.
life_disparity <- function(l, w, s = 1) drop((s * l * -log(l)) %*% w)

signed_decompose <- function(la, lb, w, nodes = SIGNED_NODES) {
  n <- ncol(la)
  W <- matrix(w, nrow(la), n, byrow = TRUE)
  ha <- log(la[, -n, drop = FALSE]) - log(la[, -1, drop = FALSE])
  hb <- log(lb[, -n, drop = FALSE]) - log(lb[, -1, drop = FALSE])
  sigma <- sign_pattern(la, lb)
  pos <- ha > 0 & hb > 0
  eta <- matrix(0, nrow(ha), n - 1)
  eta[pos] <- log(ha[pos] / hb[pos])

  CW <- Ce <- matrix(0, nrow(ha), n - 1)
  gl <- gauss_legendre(nodes)
  for (k in seq_along(gl$t)) {
    h  <- ifelse(pos, hb * exp(gl$t[k] * eta), hb + gl$t[k] * (ha - hb))
    dh <- ifelse(pos, h * eta, ha - hb)
    l <- exp(-cbind(0, row_cumsums(h)))
    CW <- CW - gl$v[k] * dh * tail_after(W * sigma * l)
    Ce <- Ce - gl$v[k] * dh * tail_after(W * l)
  }
  list(CW = CW, Ce = Ce, W1 = drop(abs(la - lb) %*% w), gap = drop((la - lb) %*% w),
       edag_A = life_disparity(la, w), edag_B = life_disparity(lb, w),
       edag_sigma_A = life_disparity(la, w, sigma),
       edag_sigma_B = life_disparity(lb, w, sigma))
}

## Contributions summed over the reporting bands, as columns prefix_band.
signed_bands <- function(m, prefix) {
  band <- cut(seq_len(ncol(m)) - 1, SIGNED_BANDS, labels = SIGNED_LABELS)
  out <- sapply(SIGNED_LABELS, function(b) rowSums(m[, band == b, drop = FALSE]))
  out <- matrix(out, nrow = nrow(m))
  colnames(out) <- paste0(prefix, "_", SIGNED_LABELS)
  data.table::as.data.table(out)
}

signed_frame <- function(la, lb, w) {
  d <- signed_decompose(la, lb, w)
  cbind(data.table::data.table(
          gap = d$gap, W1 = d$W1, two_min_PN = d$W1 - abs(d$gap),
          reversal_share = ifelse(d$W1 > 0, 1 - abs(d$gap) / d$W1, 0),
          edag_A = d$edag_A, edag_B = d$edag_B,
          edag_sigma_A = d$edag_sigma_A, edag_sigma_B = d$edag_sigma_B,
          residual = pmax(abs(rowSums(d$CW) - d$W1), abs(rowSums(d$Ce) - d$gap))),
        signed_bands(d$Ce, "Ce"), signed_bands(d$CW, "CW"))
}

run_signed <- function() {
  rule("signed   (signed_le.R)")
  tables <- load_period_lifetables()

  cat("\n[1] Cross-country pairs, 1990-2020\n")
  sm <- survivorship_matrix(tables[Sex %in% c("Women", "Men") & Year >= 1990 & Year <= 2020])
  w <- age_weights(sm$ages)
  pairs <- pairs_within_group(sm$index)
  swap <- drop(sm$lx %*% w)
  swap <- swap[pairs[, 2]] > swap[pairs[, 1]]
  a <- ifelse(swap, pairs[, 2], pairs[, 1])
  b <- ifelse(swap, pairs[, 1], pairs[, 2])
  blocks <- split(seq_along(a), ceiling(seq_along(a) / 5000))
  cross <- data.table::rbindlist(lapply(blocks, function(i)
    signed_frame(sm$lx[a[i], ], sm$lx[b[i], ], w)))
  sub <- cross[reversal_share > 0.05]
  crossing <- data.table::rbindlist(lapply(SIGNED_LABELS, function(l) data.table::data.table(
    comparison = "cross-country", age_band = l,
    quantity = c("gap", "W1", "2min(P,N)"), n_pairs = nrow(sub),
    mean_contribution = c(mean(sub[[paste0("Ce_", l)]]), mean(sub[[paste0("CW_", l)]]),
                          mean(sub[[paste0("CW_", l)]] - sub[[paste0("Ce_", l)]])))))
  data.table::fwrite(crossing, file.path(RESULTS, "signed_crossing_by_age.csv"))
  cat(sprintf("  %s pairs, largest residual %.1e\n",
              format(nrow(cross), big.mark = ","), max(cross$residual)))

  narrows <- cross$edag_A < cross$edag_B
  closer <- cross$edag_sigma_A < cross$edag_sigma_B
  data.table::fwrite(data.table::data.table(
    comparison = "cross-country", n_pairs = nrow(cross),
    pct_decline_narrows_gap = 100 * mean(narrows),
    pct_decline_reduces_W1 = 100 * mean(closer),
    pct_opposite_directions = 100 * mean(narrows != closer)),
    file.path(RESULTS, "signed_summary.csv"))

  cat("\n[2] The examples of Tables 3 to 5\n")
  bands <- by_age <- list()
  wanted <- unique(vapply(unlist(lapply(SIGNED_EXAMPLES, `[`, 2:3), recursive = FALSE),
                          paste, character(1), collapse = "\r"))
  sm <- survivorship_matrix(tables[paste(Country, Sex, Year, sep = "\r") %in% wanted])
  key <- function(cn, s, y) paste(cn, s, y, sep = "\r")
  rows <- key(sm$index$Country, sm$index$Sex, sm$index$Year)
  for (e in SIGNED_EXAMPLES) {
    la <- sm$lx[match(paste(e[[2]], collapse = "\r"), rows), , drop = FALSE]
    lb <- sm$lx[match(paste(e[[3]], collapse = "\r"), rows), , drop = FALSE]
    if (sum(lb %*% w) > sum(la %*% w)) { tmp <- la; la <- lb; lb <- tmp }
    d <- signed_decompose(la, lb, w)
    s <- sign_pattern(la, lb)
    n <- ncol(la)
    own <- 0.5 * la[, -n]
    bands[[length(bands) + 1L]] <- cbind(
      example = e[[1]], signed_frame(la, lb, w),
      e_sigma_A = sum(la * s * w), e_sigma_B = sum(lb * s * w),
      ## P(random B outlives random A), Vaupel et al. (2021): int d_A(x) l_B(x) dx
      outsurvival = sum(-diff(c(la, 0)) * (c(lb) + c(lb[-1], 0)) / 2))
    by_age[[length(by_age) + 1L]] <- data.table::data.table(
      example = e[[1]], age = sm$ages[-n], Ce = d$Ce[1, ], CW = d$CW[1, ],
      e_A = (own + tail_after(la * rep(w, each = 1))[1, ]) / la[, -n],
      etilde_A = (own * s[, -n] + tail_after(la * s * rep(w, each = 1))[1, ]) / la[, -n],
      sigma = s[1, -n])
  }
  data.table::fwrite(data.table::rbindlist(bands), file.path(RESULTS, "signed_examples.csv"))
  data.table::fwrite(data.table::rbindlist(by_age), file.path(RESULTS, "signed_examples_by_age.csv"))
  worst <- max(cross$residual, data.table::rbindlist(bands)$residual)
  cat(sprintf("\n[3] Largest residual of any decomposition: %.2e\n", worst))
  stopifnot(worst < 1e-6)
  invisible(NULL)
}
