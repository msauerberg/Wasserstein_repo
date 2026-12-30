## Reading the HMD tables that download_data.py cached under data/.
##
## Mirrors the loader half of src/hmd_download.py.  Nothing here downloads:
## the Python script owns that, and this reads exactly the files it wrote, so
## the two versions cannot be looking at different data.

suppressPackageStartupMessages(library(data.table))

## Populations that duplicate one another.  Near-identical survivorship curves
## cross constantly for purely numerical reasons, which distorts any statistic
## about how often they cross.
REDUNDANT_POPULATIONS <- c(
  "FRACNP",              # civilian France; FRATNP (total) is kept
  "DEUTE", "DEUTW",      # East and West Germany; DEUTNP is kept
  "GBRCENW", "GBR_NP",   # civilian E&W and the whole UK; GBRTENW is kept
  "NZL_MA", "NZL_NM"     # Maori / non-Maori New Zealand; NZL_NP is kept
)

## data.table's setorderv sorts character columns in the C locale, which is
## the byte order Python's sorted() uses; R's default collation is not, and
## would order "GBR_NP" against "GBRCENW" the other way round.

.parse_age <- function(x) as.integer(sub("[+]$", "", trimws(as.character(x))))

## Coerce types, resolve "110+" and drop rows without a usable qx.
.clean_lifetable <- function(dt) {
  dt <- copy(dt)
  dt[, Age := .parse_age(Age)]
  dt[, Year := suppressWarnings(as.integer(Year))]
  for (col in intersect(c("mx", "qx", "ax", "lx", "dx", "Lx", "Tx", "ex"), names(dt)))
    set(dt, j = col, value = suppressWarnings(as.numeric(dt[[col]])))
  dt <- dt[!is.na(Year) & !is.na(qx)]
  setorderv(dt, c("Country", "Sex", "Year", "Age"))
  dt[]
}

## Keep only country/sex/year series that cover the full age range.  Dropping
## the incomplete *series* rather than the whole year keeps far more data and
## never mixes a truncated life table into a comparison.
.drop_incomplete_series <- function(dt, age_col = "Age") {
  n <- dt[, .N, by = .(Country, Sex, Year)]
  full <- max(n$N)
  keep <- n[N == full, .(Country, Sex, Year)]
  dt[keep, on = .(Country, Sex, Year)]
}

load_period_lifetables <- function(path = PERIOD_FILE, drop_incomplete = TRUE) {
  if (!file.exists(path))
    stop(sprintf("%s is missing.\nRun  python download_data.py", path))
  dt <- fread(path, showProgress = FALSE, na.strings = c("", ".", "NA"))
  dt <- .clean_lifetable(dt)
  if (drop_incomplete) .drop_incomplete_series(dt) else dt
}

.clean_counts <- function(dt, value_name) {
  dt <- copy(dt)
  dt[, Age := .parse_age(Age)]
  dt[, Year := suppressWarnings(as.integer(Year))]
  set(dt, j = value_name, value = suppressWarnings(as.numeric(dt[[value_name]])))
  dt <- dt[!is.na(Year) & !is.na(get(value_name))]
  setorderv(dt, c("Country", "Sex", "Year", "Age"))
  dt[]
}

load_deaths <- function(path = DEATHS_FILE) {
  if (!file.exists(path)) stop(sprintf("%s is missing.  Run  python download_data.py", path))
  .clean_counts(fread(path, showProgress = FALSE, na.strings = c("", ".", "NA")), "Deaths")
}

load_exposures <- function(path = EXPOSURES_FILE) {
  if (!file.exists(path)) stop(sprintf("%s is missing.  Run  python download_data.py", path))
  .clean_counts(fread(path, showProgress = FALSE, na.strings = c("", ".", "NA")), "Exposure")
}

CAUSE_OF_DEATH_FILES <- c("FRATNP_d_short_idr.csv", "FRATNP_e.csv",
                          "USA_d_short_idr.csv", "USA_e.csv")

have_cause_of_death_data <- function(data_dir = DATA)
  all(file.exists(file.path(data_dir, CAUSE_OF_DEATH_FILES)))
