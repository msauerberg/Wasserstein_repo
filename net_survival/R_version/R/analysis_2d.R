## Two-dimensional Wasserstein analysis: age *and* cause of death.
##
## The R counterpart of lib/analysis_2d.py.  The one-dimensional distance
## treats every death as a point on the age axis, so two populations can have
## identical age-at-death distributions and still differ completely in what
## people die of.  This puts the deaths on a two-dimensional grid of
## (age, cause) and transports mass across both axes, with a fixed penalty
## lambda for moving mass between causes:
##
##   M_ij = |x_i - x_j| + lambda * 1{c_i != c_j}
##
## Cause-of-death counts and exposures come from the Human Cause-of-Death
## Database, which has no download API: they must be fetched by hand into
## ../data.  Everything else in this replication runs without them.
##
## The optimal-transport problem is solved with the `transport` package's
## network-simplex solver, the R equivalent of the POT `ot.emd2` the Python
## version uses.

suppressPackageStartupMessages(library(transport))

## The abridged age groups of the cause-of-death files, in order.
AGE_GROUPS <- c(m0 = "0", m1 = "1-4", m5 = "5-9", m10 = "10-14", m15 = "15-19",
                m20 = "20-24", m25 = "25-29", m30 = "30-34", m35 = "35-39",
                m40 = "40-44", m45 = "45-49", m50 = "50-54", m55 = "55-59",
                m60 = "60-64", m65 = "65-69", m70 = "70-74", m75 = "75-79",
                m80 = "80-84", m85 = "85-89", m90 = "90-94", m95p = "95+")
AGE_ORDER <- unname(AGE_GROUPS)

DEATH_COLS <- paste0("d", sub("^m", "", names(AGE_GROUPS)))
EXPOSURE_COLS <- paste0("e", sub("^m", "", names(AGE_GROUPS)))
RATE_COLS <- names(AGE_GROUPS)

## Short cause list of the HCD, collapsed into four groups.
CAUSE_GROUPS <- c(S002 = "Cancer", S007 = "CVD", S008 = "CVD", S009 = "CVD",
                  S016 = "External")
CAUSE_ORDER <- c("Cancer", "CVD", "External", "Rest")

SEX_NAMES <- c("1" = "Men", "2" = "Women")

## HCD sex codes 1 and 2 are men and women; anything else (3 is both sexes)
## keeps its own code as a label, as the Python version does.
sex_name <- function(code) {
  code <- as.character(code)
  out <- unname(SEX_NAMES[code])
  ifelse(is.na(out), code, out)
}

COUNTRY_FILES <- list(
  FRATNP = c("FRATNP_d_short_idr.csv", "FRATNP_e.csv"),
  USA    = c("USA_d_short_idr.csv", "USA_e.csv"))

LAMBDAS <- c(2, 5, 8)
YEARS_2D <- c(2015, 2019)


## Lower bound of an age-group label.
age_start <- function(label) {
  vapply(label, function(a) {
    if (grepl("[+]$", a)) return(as.numeric(sub("[+]$", "", a)))
    if (grepl("-", a)) return(as.numeric(sub("-.*$", "", a)))
    as.numeric(a)
  }, numeric(1), USE.NAMES = FALSE)
}

## Midpoint of an age-group label; the open-ended group gets +2.5.
age_midpoint <- function(label) {
  vapply(label, function(a) {
    if (a == "0") return(0.5)
    if (grepl("[+]$", a)) return(as.numeric(sub("[+]$", "", a)) + 2.5)
    parts <- as.numeric(strsplit(a, "-")[[1]])
    (parts[1] + parts[2]) / 2
  }, numeric(1), USE.NAMES = FALSE)
}

MIDPOINTS <- age_midpoint(AGE_ORDER)


# --------------------------------------------------------------------------
# Loading and reshaping
# --------------------------------------------------------------------------

## Cause-specific death counts and all-cause exposures.
load_cause_data <- function(years, data_dir = DATA) {
  deaths <- list(); exposures <- list()
  for (country in names(COUNTRY_FILES)) {
    files <- COUNTRY_FILES[[country]]
    d <- data.table::fread(file.path(data_dir, files[1]), showProgress = FALSE)
    e <- data.table::fread(file.path(data_dir, files[2]), showProgress = FALSE)
    deaths[[country]] <- d[, c("country", "year", "sex", "cause", DEATH_COLS), with = FALSE]
    exposures[[country]] <- e[, c("country", "year", "sex", EXPOSURE_COLS), with = FALSE]
  }
  deaths <- data.table::rbindlist(deaths)
  exposures <- data.table::rbindlist(exposures)
  ## S000 is the all-cause total and would double-count every death.
  deaths <- deaths[cause != "S000" & year >= years[1] & year <= years[2]]
  exposures <- exposures[year >= years[1] & year <= years[2]]
  list(deaths = deaths, exposures = exposures)
}

## m(x) = D(x) / N(x) per cause, from counts and exposures.
death_rates <- function(deaths, exposures) {
  merged <- merge(deaths, exposures, by = c("country", "year", "sex"),
                  allow.cartesian = TRUE)
  rates <- merged[, .(country, year, sex, cause)]
  for (i in seq_along(DEATH_COLS)) {
    d <- suppressWarnings(as.numeric(merged[[DEATH_COLS[i]]]))
    n <- suppressWarnings(as.numeric(merged[[EXPOSURE_COLS[i]]]))
    d[is.na(d)] <- 0; n[is.na(n)] <- 0
    rates[, (RATE_COLS[i]) := ifelse(n > 0, d / n, 0)]
  }
  rates
}

## Melt a wide age table into country, year, sex, cause, age, <value>, with
## every (cause, age) cell reinstated so that the joint matrices line up.
to_long <- function(dt, value_name, source_cols, code_map) {
  dt <- data.table::copy(dt)
  for (col in source_cols) {
    if (!(col %in% names(dt))) dt[, (col) := 0]
    v <- dt[[col]]
    if (is.character(v)) v[v == "."] <- "0"
    dt[, (col) := {x <- suppressWarnings(as.numeric(v)); x[is.na(x)] <- 0; x}]
  }
  long <- data.table::melt(dt, id.vars = c("country", "year", "sex", "cause"),
                           measure.vars = source_cols,
                           variable.name = "age_code", value.name = value_name,
                           variable.factor = FALSE)
  long[, age := code_map[age_code]]
  long[, cause := {g <- CAUSE_GROUPS[cause]; g[is.na(g)] <- "Rest"; unname(g)}]
  long <- long[, .(v = sum(get(value_name))),
               by = .(country, year, sex, cause, age)]
  data.table::setnames(long, "v", value_name)

  full <- data.table::CJ(country = unique(long$country), year = unique(long$year),
                         sex = unique(long$sex), cause = CAUSE_ORDER,
                         age = AGE_ORDER, sorted = FALSE, unique = TRUE)
  out <- long[full, on = .(country, year, sex, cause, age)]
  out[is.na(get(value_name)), (value_name) := 0]
  out[]
}

## Life-table deaths l(x) * m(x) by cause, plus e0, per population.
##
## Standard abridged life table on the all-cause rates, with the resulting
## d(x) split between causes in proportion to their share of m(x).  Deaths sum
## to one within each country/year/sex.
multi_decrement_life_table <- function(long_rates) {
  starts <- age_start(AGE_ORDER)
  n <- c(diff(starts), 5)
  ax <- n / 2

  keys <- unique(long_rates[, .(country, year, sex)])
  data.table::setorderv(keys, c("country", "year", "sex"))
  frames <- vector("list", nrow(keys))
  for (k in seq_len(nrow(keys))) {
    g <- long_rates[keys[k], on = .(country, year, sex)]
    wide <- data.table::dcast(g, age ~ cause, value.var = "death_rate",
                              fun.aggregate = sum, fill = 0)
    mx_cause <- as.matrix(wide[match(AGE_ORDER, wide$age), CAUSE_ORDER, with = FALSE])
    mx_cause[is.na(mx_cause)] <- 0
    mx <- rowSums(mx_cause)

    qx <- pmin(pmax((n * mx) / (1 + (n - ax) * mx), 0), 1)
    qx[length(qx)] <- 1                      # close the open-ended age group
    lx <- c(1, dcumprod(1 - qx)[-length(qx)])
    dx <- lx * qx

    Lx <- n * (lx - dx) + ax * dx
    Lx[length(Lx)] <- if (mx[length(mx)] > 0) lx[length(lx)] / mx[length(mx)] else 0
    Tx <- rev(dcumsum(rev(Lx)))
    e0 <- Tx[1] / lx[1]

    share <- ifelse(mx > 0, 1, 0) * mx_cause / ifelse(mx > 0, mx, 1)
    deaths <- dx * share                     # (age x cause), rows scaled by dx

    frames[[k]] <- data.table::data.table(
      country = keys$country[k], year = keys$year[k], sex = keys$sex[k],
      age = rep(AGE_ORDER, each = length(CAUSE_ORDER)),
      cause = rep(CAUSE_ORDER, times = length(AGE_ORDER)),
      deaths = as.vector(t(deaths)),
      e0 = e0)
  }
  data.table::rbindlist(frames)
}

## Observed death counts N(x) * m(x), in the same long shape.
observed_deaths_long <- function(deaths) {
  code_map <- stats::setNames(unname(AGE_GROUPS), DEATH_COLS)
  long <- to_long(deaths, "deaths", DEATH_COLS, code_map)
  long[, deaths := deaths / sum(deaths), by = .(country, year, sex)]
  long[, e0 := NA_real_]                     # no life table behind these counts
  long[]
}


# --------------------------------------------------------------------------
# Wasserstein distances
# --------------------------------------------------------------------------

## (n_age x n_cause) matrix of death shares, normalised to sum to 1.
joint_matrix <- function(dt) {
  wide <- data.table::dcast(dt, age ~ cause, value.var = "deaths",
                            fun.aggregate = sum, fill = 0)
  m <- as.matrix(wide[match(AGE_ORDER, wide$age), CAUSE_ORDER, with = FALSE])
  m[is.na(m)] <- 0
  m <- pmax(m, 0)
  total <- sum(m)
  if (total <= 0) stop("no deaths in this population")
  m / total
}

## Cost of moving one unit of mass between two (age, cause) cells, laid out to
## match a row-major flatten of (age, cause).
cost_matrix <- function(lambda_cause) {
  n_age <- length(AGE_ORDER); n_cause <- length(CAUSE_ORDER)
  age_cost <- abs(outer(MIDPOINTS, MIDPOINTS, "-"))
  cause_cost <- lambda_cause * (1 - diag(n_cause))
  ## kron(age_cost, ones) + kron(ones, cause_cost)
  age_part <- age_cost[rep(seq_len(n_age), each = n_cause),
                       rep(seq_len(n_age), each = n_cause)]
  cause_part <- cause_cost[rep(seq_len(n_cause), times = n_age),
                           rep(seq_len(n_cause), times = n_age)]
  age_part + cause_part
}

## Optimal-transport distance on the joint (age, cause) distribution.
##
## Cells with no mass are dropped before the solve: they cannot appear in an
## optimal plan, and the network-simplex solver wants strictly positive
## supplies and demands.
wasserstein_2d <- function(joint_a, joint_b, lambda_cause, C = NULL) {
  a <- as.vector(t(joint_a)); b <- as.vector(t(joint_b))
  a <- a / sum(a); b <- b / sum(b)
  if (is.null(C)) C <- cost_matrix(lambda_cause)
  ia <- which(a > 0); ib <- which(b > 0)
  as.numeric(transport::wasserstein(a[ia], b[ib], p = 1,
                                    costm = C[ia, ib, drop = FALSE],
                                    method = "networkflow"))
}

## l(x) = P(age at death >= x) on the abridged grid, with l(0) = 1.
survival_from_shares <- function(shares)
  1 - c(0, dcumsum(shares)[-length(shares)])

## The one-dimensional W1 between two discrete distributions on a shared
## support, by the standard CDF route -- an independent cross-check on the
## survivorship integral, as scipy's implementation is in the Python version.
w1_on_support <- function(support, wa, wb) {
  Fa <- dcumsum(wa / sum(wa)); Fb <- dcumsum(wb / sum(wb))
  sum(abs(Fa[-length(Fa)] - Fb[-length(Fb)]) * diff(support))
}


# --------------------------------------------------------------------------
# The pairwise comparison
# --------------------------------------------------------------------------

## All country pairs, per year and sex: distances and crossover diagnostics.
##
## Returns (all_cause, by_cause).  all_cause carries one row per pair with the
## 1D and 2D distances plus the age-marginal crossover metrics; by_cause one
## row per pair and cause with the crossover metrics of that cause's own age
## distribution -- two populations can agree on the all-cause age pattern while
## their cancer and cardiovascular deaths cross.
compare_populations <- function(life_table, lambdas, framework) {
  all_cause <- list(); by_cause <- list()
  costs <- lapply(lambdas, cost_matrix)

  strata <- unique(life_table[, .(year, sex)])
  data.table::setorderv(strata, c("year", "sex"))
  for (s in seq_len(nrow(strata))) {
    group <- life_table[strata[s], on = .(year, sex)]
    countries <- sort(unique(group$country))
    joints <- lapply(countries, function(c) joint_matrix(group[country == c]))
    names(joints) <- countries
    e0 <- vapply(countries, function(c) group[country == c, e0][1], numeric(1))

    for (i in seq_len(length(countries) - 1)) for (j in (i + 1):length(countries)) {
      c1 <- countries[i]; c2 <- countries[j]
      margin_1 <- rowSums(joints[[c1]]); margin_2 <- rowSums(joints[[c2]])
      l1 <- survival_from_shares(margin_1); l2 <- survival_from_shares(margin_2)

      metrics <- compare_pair_block(MIDPOINTS, matrix(l1, 1), matrix(l2, 1),
                                    start_ages = START_AGES, weight_rule = "grid")
      swapped <- metrics$swapped
      metrics[, swapped := NULL]
      country_a <- if (swapped) c2 else c1
      country_b <- if (swapped) c1 else c2

      row <- data.table::data.table(
        framework = framework, country_A = country_a, country_B = country_b,
        year = as.integer(strata$year[s]),
        sex = sex_name(strata$sex[s]),
        e0_A = e0[[country_a]], e0_B = e0[[country_b]],
        mean_age_at_death_A = MIDPOINTS[1] + metrics$ex_A,
        mean_age_at_death_B = MIDPOINTS[1] + metrics$ex_B,
        ## the CDF route, as a cross-check on the survivorship integral
        W1_age_scipy = w1_on_support(MIDPOINTS, margin_1, margin_2))
      row <- cbind(row, metrics)
      for (k in seq_along(lambdas))
        row[, (sprintf("W2d_lambda%g", lambdas[k])) :=
              wasserstein_2d(joints[[c1]], joints[[c2]], lambdas[k], costs[[k]])]
      all_cause[[length(all_cause) + 1L]] <- row

      ## Within-cause age distributions.
      for (k in seq_along(CAUSE_ORDER)) {
        share_1 <- joints[[c1]][, k]; share_2 <- joints[[c2]][, k]
        if (sum(share_1) <= 0 || sum(share_2) <= 0) next
        cm <- compare_pair_block(
          MIDPOINTS,
          matrix(survival_from_shares(share_1 / sum(share_1)), 1),
          matrix(survival_from_shares(share_2 / sum(share_2)), 1),
          start_ages = START_AGES, weight_rule = "grid")
        sw <- cm$swapped
        cm[, swapped := NULL]
        a <- if (sw) c2 else c1
        b <- if (sw) c1 else c2
        by_cause[[length(by_cause) + 1L]] <- cbind(data.table::data.table(
          framework = framework, cause = CAUSE_ORDER[k],
          country_A = a, country_B = b,
          year = as.integer(strata$year[s]),
          sex = sex_name(strata$sex[s]),
          share_of_deaths_A = sum(joints[[a]][, k]),
          share_of_deaths_B = sum(joints[[b]][, k])), cm)
      }
    }
  }
  list(all_cause = data.table::rbindlist(all_cause),
       by_cause = data.table::rbindlist(by_cause))
}


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

run_2d <- function(years = YEARS_2D, lambdas = LAMBDAS) {
  rule("2d   (analysis_2d.R)")
  if (!have_cause_of_death_data()) {
    cat("  The cause-of-death files are missing from ../data.\n")
    cat("  They have no download API: get them by hand from\n")
    cat("  https://mortality.org/Data/HCD  and put the CSV files in ../data.\n")
    cat("  Everything except Figure 6 reproduces without them.\n")
    return(invisible(1))
  }

  cat(sprintf("\nLoading cause-of-death data, %d-%d ...\n", years[1], years[2]))
  cd <- load_cause_data(years)
  cat(sprintf("  %s death rows, %s exposure rows, countries %s\n",
              format(nrow(cd$deaths), big.mark = ","),
              format(nrow(cd$exposures), big.mark = ","),
              paste(sort(unique(cd$deaths$country)), collapse = " ")))

  cat("\n[1] Multi-decrement life tables\n")
  rates <- death_rates(cd$deaths, cd$exposures)
  long_rates <- to_long(rates, "death_rate", RATE_COLS, AGE_GROUPS)
  life_table <- multi_decrement_life_table(long_rates)
  data.table::fwrite(life_table, file.path(RESULTS, "2d_life_tables.csv"))
  totals <- life_table[, .(s = sum(deaths)), by = .(country, year, sex)]
  cat(sprintf("  %d populations; life-table deaths sum to %.6f-%.6f\n",
              nrow(totals), min(totals$s), max(totals$s)))
  e0 <- life_table[, .(e0 = e0[1]), by = .(country, year, sex)]
  data.table::setorderv(e0, c("country", "year", "sex"))
  e0[, sex := sex_name(sex)]
  data.table::fwrite(e0, file.path(RESULTS, "2d_life_expectancy.csv"))
  cat("  -> results/2d_life_tables.csv, results/2d_life_expectancy.csv\n")

  cat("\n[2] Observed deaths N(x)*m(x) for the population framework\n")
  observed <- observed_deaths_long(cd$deaths)

  cat("\n[3] Distances and crossover diagnostics\n")
  lt_res <- compare_populations(life_table, lambdas, "life table")
  pop_res <- compare_populations(observed, lambdas, "population")
  all_cause <- data.table::rbindlist(list(lt_res$all_cause, pop_res$all_cause))
  by_cause <- data.table::rbindlist(list(lt_res$by_cause, pop_res$by_cause))
  data.table::fwrite(all_cause, file.path(RESULTS, "2d_pairs_all_cause.csv"))
  data.table::fwrite(by_cause, file.path(RESULTS, "2d_pairs_by_cause.csv"))
  cat(sprintf("  %s all-cause comparisons -> results/2d_pairs_all_cause.csv\n",
              format(nrow(all_cause), big.mark = ",")))
  cat(sprintf("  %s cause-specific comparisons -> results/2d_pairs_by_cause.csv\n",
              format(nrow(by_cause), big.mark = ",")))
  cat(sprintf("  max |CDF integral - CDF route| on the age marginal: %.2e\n",
              max(abs(all_cause$W1 - all_cause$W1_age_scipy))))

  cat("\n[4] Crossover summaries\n")
  summary <- data.table::rbindlist(lapply(
    unlist(lapply(unique(all_cause$framework), function(f)
      lapply(SUFFIXES, function(s) list(f = f, s = s))), recursive = FALSE),
    function(x) crossover_summary(all_cause[framework == x$f], suffix = x$s,
                                  label = x$f)))
  data.table::fwrite(summary, file.path(RESULTS, "2d_crossover_summary.csv"))
  show <- c("framework", "start_age", "n_pairs", "pct_with_crossing",
            "pct_multiple_crossings", "mean_n_crossings",
            "median_first_crossing_age", "mean_W1", "mean_ex_diff",
            "mean_2min_PN")
  print(summary[, ..show], digits = 4)

  cause_summary <- data.table::rbindlist(lapply(
    unlist(lapply(unique(by_cause$framework), function(f)
      lapply(SUFFIXES, function(s) list(f = f, s = s))), recursive = FALSE),
    function(x) crossover_summary(by_cause[framework == x$f], suffix = x$s,
                                  group_cols = "cause", label = x$f)))
  data.table::fwrite(cause_summary,
                     file.path(RESULTS, "2d_crossover_summary_by_cause.csv"))
  cat("\n")
  show <- c("framework", "cause", "start_age", "n_pairs", "pct_with_crossing",
            "mean_n_crossings", "median_first_crossing_age", "mean_W1",
            "mean_2min_PN")
  print(cause_summary[, ..show], digits = 4)
  cat("\n  -> results/2d_crossover_summary.csv\n")
  cat("  -> results/2d_crossover_summary_by_cause.csv\n")

  cat("\n[5] Checking W1 = (e0A - e0B) + 2 min(P, N) on the age marginal\n")
  rows <- list()
  for (scope in c("all causes", "by cause")) {
    source_dt <- if (scope == "all causes") all_cause else by_cause
    for (f in unique(source_dt$framework)) for (s in SUFFIXES) {
      frame <- source_dt[framework == f]
      rows[[length(rows) + 1L]] <- list(
        framework = f, scope = scope,
        start_age = if (s == "") 0L else as.integer(sub("_", "", s)),
        n_pairs = nrow(frame),
        max_abs_residual = max(abs(frame[[paste0("identity_residual", s)]])),
        pct_no_crossover = 100 * mean(frame[[paste0("min_PN", s)]] < 1e-12))
    }
  }
  identity <- data.table::rbindlist(rows)
  data.table::fwrite(identity, file.path(RESULTS, "2d_identity_check.csv"))
  print(identity, digits = 4)
  cat("  -> results/2d_identity_check.csv\n")
  invisible(0)
}
