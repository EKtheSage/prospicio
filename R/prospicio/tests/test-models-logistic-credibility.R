source("R/prospicio/tests/helper.R")
library(prospicio)

ref <- function(...) reference("logistic_credibility_reference.csv", ...)

# Synthetic panel matching validation/scripts/logistic_credibility_reference.py.
accounts <- c(
  "A", "A", "A", "A",
  "B", "B", "B", "B", "B",
  "C", "C", "C",
  "D", "D", "D", "D", "D",
  "E", "E", "E", "E", "E",
  "F", "F", "F", "F", "F"
)
periods <- c(
  2000, 2001, 2003, 2004,
  2000, 2001, 2002, 2003, 2004,
  2002, 2003, 2004,
  2000, 2001, 2002, 2003, 2004,
  2000, 2001, 2002, 2003, 2004,
  2000, 2001, 2002, 2003, 2004
)
exposure <- c(
  100, 120, 140, 150,
  0, 200, 220, 240, 250,
  500, 550, 600,
  900, 950, 1000, 1050, 1100,
  2500, 2600, 2700, 2800, 2900,
  6000, 6200, 6400, 6600, 6800
)
amounts <- c(
  80, 0, 98, 105,
  0, 120, 154, 168, 187.5,
  325, 385, 468,
  630, 712.5, 700, 840, 825,
  1500, 1690, 1755, 1960, 2030,
  4800, 5270, 5120, 5610, 5440
)
is_train <- c(
  FALSE, TRUE, TRUE, FALSE,
  FALSE, TRUE, TRUE, TRUE, FALSE,
  FALSE, TRUE, FALSE,
  FALSE, TRUE, TRUE, TRUE, FALSE,
  FALSE, TRUE, TRUE, TRUE, FALSE,
  FALSE, TRUE, TRUE, TRUE, FALSE
)

panel <- experience_panel(
  accounts, periods, exposure, amounts, is_train,
  input = "amount", max_lags = 4, calendar_normalization = FALSE, exposure_bands = 3
)

stopifnot(panel$n_rows == length(accounts))
stopifnot(panel$input == "amount")
stopifnot(is.null(panel$counts))
stopifnot(identical(dim(panel$lag_exposures), c(length(accounts), 4L)))
# Row 3 is (A, 2003): lag 1 missing, lag 2 explicit zero, lag 3 = 2000.
stopifnot(identical(as.logical(panel$lag_present[3, ]), c(FALSE, TRUE, TRUE, FALSE)))
stopifnot(is.nan(panel$lag_ratios[3, 1]))
stopifnot(panel$lag_ratios[3, 2] == 0)
near(panel$lookback_exposure[3], ref(case = "synthetic_raw", quantity = "lookback_exposure", arg = "A:2003"), rel = 1e-11)
near(panel$past_average[3], ref(case = "synthetic_raw", quantity = "past_average", arg = "A:2003"), rel = 1e-11)
near(ewma_experience(panel, 0.5)[3], ref(case = "synthetic_raw", quantity = "ewma_0.5", arg = "A:2003"), rel = 1e-11)
near(panel$cv[3], ref(case = "synthetic_raw", quantity = "cv", arg = "A:2003"), rel = 1e-11)

# Zero-exposure & zero-lookback rows branch without log(0).
stopifnot(is.nan(panel$log_exposure_std[5]))
stopifnot(panel$lookback_exposure[6] == 0)
stopifnot(is.nan(panel$log_lookback_exposure_std[6]))

# One-lag observation (C, 2003) at row 11.
stopifnot(panel$lag_count[11] == 1)
near(panel$past_average[11], ref(case = "synthetic_raw", quantity = "past_average", arg = "C:2003"), rel = 1e-11)

# Training-only standardization & tercile breaks.
near(panel$standardization$log_exposure$mean, ref(case = "synthetic_raw", quantity = "std_log_exposure_mean", arg = "train"), rel = 1e-11)
near(panel$standardization$log_lookback_exposure$sd, ref(case = "synthetic_raw", quantity = "std_log_lookback_sd", arg = "train"), rel = 1e-11)
near(panel$standardization$exposure_band_breaks[1], ref(case = "synthetic_raw", quantity = "tercile_break", arg = "0"), rel = 1e-11)
near(panel$standardization$exposure_band_breaks[2], ref(case = "synthetic_raw", quantity = "tercile_break", arg = "1"), rel = 1e-11)

# Unseen account scoring using frozen training standardization.
unseen <- experience_panel_new(panel, c("Z_NEW", "Z_NEW"), c(2003, 2004), c(800, 820), c(560, 615))
stopifnot(all(!unseen$is_train))
near(unseen$log_exposure_std[2], ref(case = "synthetic_raw", quantity = "unseen_log_exposure_std", arg = "Z_NEW:2004"), rel = 1e-11)
near(unseen$log_lookback_exposure_std[2], ref(case = "synthetic_raw", quantity = "unseen_log_lookback_std", arg = "Z_NEW:2004"), rel = 1e-11)
near(unseen$log_account_mean_exposure_std[2], ref(case = "synthetic_raw", quantity = "unseen_log_ame_std", arg = "Z_NEW:2004"), rel = 1e-11)

# Calendar normalization & signal check.
cal <- experience_panel(
  accounts, periods, exposure, amounts, is_train,
  input = "amount", max_lags = 4, calendar_normalization = TRUE, exposure_bands = 3
)
near(cal$period_means[["2003"]], ref(case = "synthetic_cal", quantity = "period_mean", arg = "2003"), rel = 1e-11)
near(cal$past_average[3], ref(case = "synthetic_cal", quantity = "past_average", arg = "A:2003"), rel = 1e-11)

sig <- signal_check(cal, training_only = TRUE)
near(sig$overall$slope, ref(case = "synthetic_cal", quantity = "signal_slope", arg = "overall"), rel = 1e-11)
near(sig$overall$r_squared, ref(case = "synthetic_cal", quantity = "signal_r2", arg = "overall"), rel = 1e-11)
for (b in c("Small", "Mid", "Large")) {
  row <- sig$by_band[sig$by_band$band == b, ]
  near(row$slope, ref(case = "synthetic_cal", quantity = "signal_slope", arg = b), rel = 1e-11)
  near(row$r_squared, ref(case = "synthetic_cal", quantity = "signal_r2", arg = b), rel = 1e-11)
}

# Held-out scoring, calibration slope & reproducible account-level bootstrap.
ti <- which(periods == 2004)
act <- panel$raw_ratios[ti]
pred <- panel$past_average[ti]
expo <- panel$exposure[ti]
bnds <- panel$exposure_band_labels[ti]
base_pred <- rep(0.75, length(ti))

near(weighted_mse(act, pred, expo, "ratio"), ref(case = "synthetic_score", quantity = "wmse_ratio", arg = "overall"), rel = 1e-11)
near(weighted_mse(act, pred, expo, "log"), ref(case = "synthetic_score", quantity = "wmse_log", arg = "overall"), rel = 1e-11)

cs <- calibration_slope(act, pred, expo, bands = bnds)
near(cs$overall$slope, ref(case = "synthetic_score", quantity = "calibration_slope", arg = "overall"), rel = 1e-11)
for (b in c("Small", "Mid", "Large")) {
  row <- cs$by_band[cs$by_band$band == b, ]
  near(row$slope, ref(case = "synthetic_score", quantity = "calibration_slope", arg = b), rel = 1e-11)
}

s1 <- score_predictions(accounts[ti], act, pred, expo, bands = bnds, reference = base_pred, n_draws = 250, level = 0.90, seed = 48)
s2 <- score_predictions(accounts[ti], act, pred, expo, bands = bnds, reference = base_pred, n_draws = 250, level = 0.90, seed = 48)
stopifnot(identical(s1, s2))
stopifnot(s1$n_accounts == 6)
near(s1$overall$normalized_gini$estimate, ref(case = "synthetic_score", quantity = "normalized_gini", arg = "overall"), rel = 1e-11)
stopifnot(s1$overall$wmse$lower <= s1$overall$wmse$upper)
stopifnot(!is.null(s1$overall$wmse_change_vs_reference))

# Count semantics & validation errors.
cp <- experience_panel(c("A", "A", "B", "B"), c(2020, 2021, 2020, 2021), c(10, 20, 5, 10), c(2, 6, 0, 3), c(FALSE, TRUE, FALSE, TRUE), input = "count", max_lags = 3)
stopifnot(cp$input == "count", identical(cp$counts, c(2, 6, 0, 3)))
expect_error_like(
  experience_panel(c("A", "A"), c(2020, 2021), c(10, 10), c(1.5, 2), c(FALSE, TRUE), input = "count"),
  "whole"
)
expect_error_like(weighted_mse(c(0, 0.5), c(0.5, 0.5), c(1, 1), "log"), "positive")

cat("models_logistic_credibility R tests passed\n")
