## One-dimensional Wasserstein analysis on HMD *period* life tables.
##
## The R counterpart of lib/analysis_1d_period.py.  Compares all-cause
## age-at-death distributions between populations and asks how far the
## Wasserstein-1 distance departs from the life-expectancy gap.  The two
## coincide exactly when the survivorship functions do not cross, so most of
## this is about crossovers.
##
## Three comparisons
##   1. cross-country -- every pair of populations within the same year and
##      sex, 1990-2020;
##   2. sex gap -- women against men within the same population and year;
##   3. time trend -- every combination of a population in 1990 with one in
##      2019, by sex, with the same-population subset reported separately.
##
## Three frameworks, on the cross-country pairs
##   life table      deaths are l(x) m(x); the curve is l(x), its integral e_0;
##   population      deaths are the observed counts N(x) m(x); the curve is the
##                   complementary CDF of that distribution;
##   constant birth  the curve is the complementary CDF of S(x,t) m(x,t), where
##                   S(x,t) are the survivors of a population fed a constant
##                   stream of births.  Its first moment is the standardized
##                   mean age at death; the integral of S itself is the
##                   cross-sectional average length of life (CAL).
##
## Everything is computed twice: as it stands, and assuming no mortality below
## age 30, so that all deaths fall at ages 30 and above.

START_AGES <- c(0, 30)
SUFFIXES   <- c("", "_30")

## The full age range the database reaches, 0..110, is the default.  There
## l(110) is negligible -- 5e-5 on average -- so the last interval needs no
## special weight and e_0 is a plain sum of l(x).
TERMINAL_A <- 2.0


## Observed deaths by age, N(x) * m(x).
##
## HMD defines the death rate as m(x) = D(x) / E(x) with E the person-years of
## exposure, so N(x) * m(x) with N = E is just the registered death count.
## Deaths_1x1 as published is used, because it carries no smoothing: the
## life-table mx is model-smoothed above roughly age 80, and forming
## Exposures * mx explicitly would differ in the oldest ages.
observed_deaths <- function(countries, year_from, year_to) {
  deaths <- load_deaths()
  deaths[Country %in% countries & Year >= year_from & Year <= year_to &
           Sex %in% c("Women", "Men")]
}


## S(x,t): survivors in the constant-birth population, by age and year.
##
## A person aged x in year t was born in t - x and passed age a in year
## t - x + a, so the proportion of that birth cohort still alive is the product
## of period survival probabilities along the Lexis diagonal,
##   S(x,t) = prod_{a=0}^{x-1} p(a, t - x + a),  S(0,t) = 1.
## Integrating over age gives the cross-sectional average length of life,
## CAL(t) = sum_x S(x,t).
##
## Computing S up to `max_age` needs an uninterrupted period series covering
## years t - max_age to t; series that lack it are dropped, which is why this
## framework covers far fewer populations than the other two.
cal_survival_matrix <- function(dt, years, max_age = 100) {
  ages <- 0:max_age
  keys <- list(); rows <- list()

  groups <- unique(dt[, .(Country, Sex)])
  data.table::setorderv(groups, c("Country", "Sex"))

  for (g in seq_len(nrow(groups))) {
    country <- groups$Country[g]; sex <- groups$Sex[g]
    sub <- dt[Country == country & Sex == sex & Age <= max_age]
    wide <- data.table::dcast(sub, Year ~ Age, value.var = "qx")
    missing <- setdiff(as.character(ages), names(wide))
    if (length(missing)) for (m in missing) wide[, (m) := NA_real_]
    qx <- as.matrix(wide[, as.character(ages), with = FALSE])
    complete <- rowSums(is.na(qx)) == 0
    qx <- qx[complete, , drop = FALSE]
    avail <- wide$Year[complete]
    if (!length(avail)) next
    px <- 1 - qx

    ## Cumulative survival along each cohort's Lexis diagonal, carried as far
    ## as the data reach: S(x,t) only needs the diagonal up to age x, so a
    ## cohort with a short prefix is still usable at young ages.
    cohorts <- (min(avail) - max_age):max(avail)
    nc <- length(cohorts)
    surv <- matrix(NA_real_, nc, max_age + 1)
    surv[, 1] <- 1
    n_valid <- integer(nc)                 # leading diagonal steps available
    running <- rep(1, nc)
    alive <- rep(TRUE, nc)
    for (a in seq_len(max_age)) {          # a = 1..max_age, age index a - 1
      idx <- match(cohorts + a - 1L, avail)
      ok <- alive & !is.na(idx)
      running[ok] <- running[ok] * px[idx[ok], a]
      surv[ok, a + 1L] <- running[ok]
      n_valid[ok] <- a
      alive <- ok
      if (!any(alive)) break
    }

    for (year in years) {
      cohort_idx <- match(year - ages, cohorts)
      if (anyNA(cohort_idx)) next
      ## prefix of cohort t-x must reach age x
      if (any(n_valid[cohort_idx] < ages)) next
      curve <- surv[cbind(cohort_idx, ages + 1L)]
      if (anyNA(curve)) next
      keys[[length(keys) + 1L]] <- list(Country = country, Sex = sex,
                                        Year = as.integer(year))
      rows[[length(rows) + 1L]] <- curve
    }
  }

  if (!length(rows))
    return(list(index = data.table::data.table(Country = character(0),
                                               Sex = character(0),
                                               Year = integer(0)),
                ages = ages, lx = matrix(numeric(0), 0, length(ages))))
  index <- data.table::rbindlist(keys)
  S <- do.call(rbind, rows)
  ord <- order(index$Country, index$Sex, index$Year, method = "radix")
  list(index = index[ord], ages = ages, lx = S[ord, , drop = FALSE])
}


## Survival function of the standardized age-at-death distribution.
##
## The constant-birth population supplies the weighting function
## D_std(x,t) = S(x,t) m(x,t), whose mean is the standardized mean age at
## death.  This returns the complementary distribution function of that
## (normalised) distribution, so that W1 = sum |Gbar_A - Gbar_B| and the gap in
## the standardized mean age at death is the signed version -- the same
## geometry as the other two frameworks.
##
## S is *not* the survival function of D_std: as x grows, S(x,t) moves to an
## earlier birth cohort, so -dS/dx is not S m.  The two objects answer
## different questions and both are reported.
standardized_death_matrix <- function(dt, cal_index, cal_curves, ages) {
  rates <- data.table::dcast(dt[Age <= max(ages)], Country + Sex + Year ~ Age,
                             value.var = "mx")
  cols <- as.character(ages)
  missing <- setdiff(cols, names(rates))
  if (length(missing)) for (m in missing) rates[, (m) := NA_real_]
  mx <- as.matrix(rates[, cols, with = FALSE])
  key_rates <- paste(rates$Country, rates$Sex, rates$Year, sep = "\r")
  key_cal <- paste(cal_index$Country, cal_index$Sex, cal_index$Year, sep = "\r")
  pos <- match(key_cal, key_rates)

  keep <- !is.na(pos)
  keep[keep] <- rowSums(is.na(mx[pos[keep], , drop = FALSE])) == 0
  if (!any(keep))
    return(list(index = cal_index[0], ages = ages,
                lx = matrix(numeric(0), 0, length(ages))))

  deaths <- pmax(cal_curves[keep, , drop = FALSE] * mx[pos[keep], , drop = FALSE], 0)
  totals <- np_row_sum(deaths)
  keep2 <- totals > 0
  deaths <- deaths[keep2, , drop = FALSE]
  f <- deaths / np_row_sum(deaths)
  n <- ncol(f)
  G <- 1 - cbind(0, row_cumsum(f)[, -n, drop = FALSE])
  list(index = cal_index[keep][keep2], ages = ages, lx = G)
}


## Pairwise results for the constant-birth framework.
##
## Returns (on_S, on_Dstd).  The first compares the constant-birth survival
## curves S(x,t) themselves, whose integral is CAL.  The second compares the
## standardized age-at-death distributions S(x,t) m(x,t); that one is the
## like-for-like member of the framework comparison, since it is a
## complementary CDF as the other two frameworks' curves are.
constant_birth_frameworks <- function(lifetables, year_from, year_to, max_age,
                                      terminal = NULL) {
  years <- year_from:year_to
  sexes <- lifetables[Sex %in% c("Women", "Men")]

  cal <- cal_survival_matrix(sexes, years, max_age = max_age)
  if (nrow(cal$index) == 0) return(list(on_S = data.table::data.table(),
                                        on_D = data.table::data.table()))
  cat(sprintf("  %s constant-birth curves on ages 0-%d, %d populations\n",
              format(nrow(cal$index), big.mark = ","), max_age,
              length(unique(cal$index$Country))))

  pairs <- pairs_within_group(cal$index)
  cat(sprintf("  %s pairs to compare\n", format(nrow(pairs), big.mark = ",")))
  on_S <- tidy_pair_frame(run_pairs(cal$index, cal$ages, cal$lx, pairs,
                                    start_ages = START_AGES, terminal = terminal))

  std <- standardized_death_matrix(sexes, cal$index, cal$lx, cal$ages)
  on_D <- data.table::data.table()
  if (nrow(std$index)) {
    d_pairs <- pairs_within_group(std$index)
    on_D <- tidy_pair_frame(run_pairs(std$index, std$ages, std$lx, d_pairs,
                                      start_ages = START_AGES, terminal = terminal))
  }
  list(on_S = on_S, on_D = on_D)
}


## One row per frame and age range: crossing share, distance, and fit.
summarise_frames <- function(frames, key = "comparison") {
  rows <- list()
  for (name in names(frames)) {
    frame <- frames[[name]]
    if (is.null(frame) || nrow(frame) == 0) next
    for (suffix in SUFFIXES) {
      gap <- frame[[paste0("ex_diff", suffix)]]
      w1 <- frame[[paste0("W1", suffix)]]
      penalty <- 2 * frame[[paste0("min_PN", suffix)]]
      n_cross <- frame[[paste0("n_crossings", suffix)]]
      rev_share <- frame[[paste0("reversal_share", suffix)]]
      row <- list(
        name, if (suffix == "") 0L else as.integer(sub("_", "", suffix)),
        nrow(frame),
        100 * mean(n_cross > 0),
        100 * mean(n_cross > 1),
        ## A crossing counts as material when the runs outside the leading one
        ## command at least 5 per cent of W1.  Counting bare crossings
        ## overstates disagreement badly: most of them are weightless grazes.
        100 * mean(rev_share > 0.05),
        mean(rev_share),
        mean(frame[[paste0("advantage_regimes", suffix)]]),
        mean(n_cross), as.integer(max(n_cross)),
        stats::median(frame[[paste0("first_crossing_age", suffix)]], na.rm = TRUE),
        mean(gap), max(gap), mean(w1), max(w1),
        mean(penalty), max(penalty),
        100 * mean(penalty / ifelse(w1 == 0, NA_real_, w1), na.rm = TRUE),
        stats::cor(gap, w1),
        100 * mean((w1 - gap) > 1),
        max(abs(frame[[paste0("identity_residual", suffix)]]))
      )
      names(row) <- c(key, "start_age", "n_pairs", "pct_with_crossing",
                      "pct_multiple_crossings", "pct_material_crossing",
                      "mean_reversal_share", "mean_advantage_regimes",
                      "mean_n_crossings", "max_n_crossings",
                      "median_first_crossing_age", "mean_gap", "max_gap",
                      "mean_W1", "max_W1", "mean_2min_PN", "max_2min_PN",
                      "mean_excess_share_pct", "pearson_r",
                      "pct_gap_off_by_over_1y", "max_abs_identity_residual")
      rows[[length(rows) + 1L]] <- row
    }
  }
  data.table::rbindlist(rows)
}


## Summarise how often and where survivorship curves cross, optionally by
## group.  Used by the two-dimensional analysis.
crossover_summary <- function(dt, suffix = "", group_cols = NULL, label = NULL) {
  agg <- function(g) {
    n_cross <- g[[paste0("n_crossings", suffix)]]
    first <- g[[paste0("first_crossing_age", suffix)]]
    w1 <- g[[paste0("W1", suffix)]]
    min_pn <- g[[paste0("min_PN", suffix)]]
    list(n_pairs = nrow(g),
         pct_with_crossing = 100 * mean(n_cross > 0),
         pct_multiple_crossings = 100 * mean(n_cross > 1),
         mean_n_crossings = mean(n_cross),
         max_n_crossings = as.integer(max(n_cross)),
         mean_n_crossings_when_crossing =
           if (any(n_cross > 0)) mean(n_cross[n_cross > 0]) else NA_real_,
         median_first_crossing_age = stats::median(first, na.rm = TRUE),
         p10_first_crossing_age = unname(stats::quantile(first, 0.10, na.rm = TRUE, type = 7)),
         p90_first_crossing_age = unname(stats::quantile(first, 0.90, na.rm = TRUE, type = 7)),
         mean_W1 = mean(w1),
         mean_ex_diff = mean(g[[paste0("ex_diff", suffix)]]),
         mean_2min_PN = 2 * mean(min_pn),
         max_2min_PN = 2 * max(min_pn),
         mean_excess_share_pct =
           100 * mean(2 * min_pn / ifelse(w1 == 0, NA_real_, w1), na.rm = TRUE),
         max_abs_identity_residual =
           max(abs(g[[paste0("identity_residual", suffix)]])))
  }
  if (!is.null(group_cols) && length(group_cols)) {
    keys <- unique(dt[, group_cols, with = FALSE])
    data.table::setorderv(keys, group_cols)
    out <- data.table::rbindlist(lapply(seq_len(nrow(keys)), function(i) {
      g <- dt[keys[i], on = group_cols]
      c(as.list(keys[i]), agg(g))
    }))
  } else {
    out <- data.table::as.data.table(agg(dt))
  }
  out[, start_age := if (suffix == "") 0L else as.integer(sub("_", "", suffix))]
  if (!is.null(label)) out[, framework := label]
  lead <- intersect(c("framework", "start_age"), names(out))
  data.table::setcolorder(out, c(lead, setdiff(names(out), lead)))
  out[]
}
