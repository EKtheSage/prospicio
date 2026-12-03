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

# One-lag observation (C, 2003) at row 11 is retained with cv = NaN (<2 lags).
stopifnot(panel$lag_count[11] == 1)
stopifnot(is.nan(panel$cv[11]), is.nan(panel$cv_std[11]))
near(panel$past_average[11], ref(case = "synthetic_raw", quantity = "past_average", arg = "C:2003"), rel = 1e-11)

# Training-only standardization & tercile breaks.
near(panel$standardization$log_exposure$mean, ref(case = "synthetic_raw", quantity = "std_log_exposure_mean", arg = "train"), rel = 1e-11)
near(panel$standardization$log_lookback_exposure$sd, ref(case = "synthetic_raw", quantity = "std_log_lookback_sd", arg = "train"), rel = 1e-11)
near(panel$standardization$exposure_band_breaks[1], ref(case = "synthetic_raw", quantity = "tercile_break", arg = "0"), rel = 1e-11)
near(panel$standardization$exposure_band_breaks[2], ref(case = "synthetic_raw", quantity = "tercile_break", arg = "1"), rel = 1e-11)

# Unseen account scoring using frozen training standardization (as-of each period).
unseen <- experience_panel_new(panel, c("Z_NEW", "Z_NEW"), c(2003, 2004), c(800, 820), c(560, 615))
stopifnot(all(!unseen$is_train))
near(unseen$log_exposure_std[2], ref(case = "synthetic_raw", quantity = "unseen_log_exposure_std", arg = "Z_NEW:2004"), rel = 1e-11)
near(unseen$log_lookback_exposure_std[2], ref(case = "synthetic_raw", quantity = "unseen_log_lookback_std", arg = "Z_NEW:2004"), rel = 1e-11)
near(unseen$log_account_mean_exposure_std[1], ref(case = "synthetic_raw", quantity = "unseen_log_ame_std", arg = "Z_NEW:2003"), rel = 1e-11)
near(unseen$log_account_mean_exposure_std[2], ref(case = "synthetic_raw", quantity = "unseen_log_ame_std", arg = "Z_NEW:2004"), rel = 1e-11)

# Calendar normalization (explicit retrospective mode) & signal check.
cal <- experience_panel(
  accounts, periods, exposure, amounts, is_train,
  input = "amount", max_lags = 4, calendar_normalization = "retrospective", exposure_bands = 3
)
stopifnot(cal$calendar_normalization == "retrospective")
near(cal$period_means[["2003"]], ref(case = "synthetic_cal", quantity = "period_mean", arg = "2003"), rel = 1e-11)
near(cal$past_average[3], ref(case = "synthetic_cal", quantity = "past_average", arg = "A:2003"), rel = 1e-11)

# Default calendar_normalization = TRUE is training-only and rejects non-training periods without explicit period_means.
expect_error_like(
  experience_panel(
    accounts, periods, exposure, amounts, is_train,
    input = "amount", max_lags = 4, calendar_normalization = TRUE, exposure_bands = 3
  ),
  "missing period mean"
)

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

# Strict NA rejection on logical switches (no silent isTRUE(NA) -> FALSE fallback).
expect_error_like(signal_check(cal, training_only = NA), "logical")
expect_error_like(signal_check(cal, training_only = c(TRUE, FALSE)), "logical")
expect_error_like(
  experience_panel(c("A", "B"), c(2020, 2020), c(10, 20), c(0.5, 0.6), c(TRUE, TRUE), calendar_normalization = NA),
  "calendar_normalization"
)
sig_train <- signal_check(cal, training_only = TRUE)
sig_all <- signal_check(cal, training_only = FALSE)
stopifnot(sig_all$overall$n_obs > sig_train$overall$n_obs)

# Constant predictor 0.1 -> NaN slope/intercept/R^2 and 0 valid bootstrap draws.
cal_const <- calibration_slope(c(1, 2, 4), rep(0.1, 3), rep(1, 3))
stopifnot(is.nan(cal_const$overall$slope), is.nan(cal_const$overall$intercept), is.nan(cal_const$overall$r_squared))
sc_const <- score_predictions(c("A", "B", "C"), c(1, 2, 4), rep(0.1, 3), rep(1, 3), n_draws = 100, seed = 42)
stopifnot(
  is.nan(sc_const$overall$calibration_slope$estimate),
  sc_const$overall$calibration_slope$valid_draws == 0,
  is.nan(sc_const$overall$calibration_slope$lower),
  is.nan(sc_const$overall$calibration_slope$upper),
  sc_const$overall$wmse$valid_draws == 100
)

# Constant actual [0.7]*3 with [10, 3, 20] -> NaN Gini and 0 valid draws in both row orders.
sc_g1 <- score_predictions(c("A", "A", "B"), rep(0.7, 3), c(1, 2, 3), c(10, 3, 20), n_draws = 200, seed = 48)
sc_g2 <- score_predictions(c("A", "A", "B"), rep(0.7, 3), c(2, 1, 3), c(3, 10, 20), n_draws = 200, seed = 48)
for (sc in list(sc_g1, sc_g2)) {
  stopifnot(
    is.nan(sc$overall$normalized_gini$estimate),
    sc$overall$normalized_gini$valid_draws == 0,
    is.nan(sc$overall$normalized_gini$lower),
    is.nan(sc$overall$normalized_gini$upper),
    sc$overall$wmse$valid_draws == 200,
    sc$overall$calibration_slope$estimate == 0
  )
}

# Unseen-account as-of fallback (no future leakage).
tr_u <- experience_panel(c("A", "B", "C"), c(1, 1, 1), c(1, 10, 100), c(0.5, 0.6, 0.7), c(TRUE, TRUE, TRUE))
z1 <- experience_panel_new(tr_u, "Z", 1, 2, 0.5)
z12 <- experience_panel_new(tr_u, c("Z", "Z"), c(1, 2), c(2, 200), c(0.5, 0.6))
stopifnot(z1$account_mean_exposure == 2, z1$exposure_band_labels == "Small")
stopifnot(identical(z12$account_mean_exposure, c(2, 101)), identical(z12$exposure_band_labels, c("Small", "Large")))

# Training-only calendar normalization: mixed mask & known-year reuse & explicit future mean.
pm1 <- experience_panel(c("T", "H"), c(2020, 2020), c(100, 100), c(0.2, 0.8), c(TRUE, FALSE), calendar_normalization = TRUE)
pm2 <- experience_panel(c("T", "H"), c(2020, 2020), c(100, 100), c(0.2, 8.0), c(TRUE, FALSE), calendar_normalization = TRUE)
near(pm1$period_means[["2020"]], 0.2, abs = 1e-15)
near(pm2$period_means[["2020"]], 0.2, abs = 1e-15)
near(pm1$response[1], 1.0, abs = 1e-15)
near(pm2$response[1], 1.0, abs = 1e-15)

kn <- experience_panel(c("T1", "T2"), c(2020, 2020), c(100, 100), c(0.4, 0.6), c(TRUE, TRUE), calendar_normalization = TRUE)
s_one <- experience_panel_new(kn, "Z1", 2020, 50, 0.2)
s_two <- experience_panel_new(kn, "Z2", 2020, 50, 0.8)
s_bat <- experience_panel_new(kn, c("Z1", "Z2"), c(2020, 2020), c(50, 50), c(0.2, 0.8))
near(s_one$response[1], 0.4, abs = 1e-15)
near(s_two$response[1], 1.6, abs = 1e-15)
near(s_bat$response[1], 0.4, abs = 1e-15)
near(s_bat$response[2], 1.6, abs = 1e-15)
expect_error_like(experience_panel_new(kn, "Z1", 2021, 50, 0.6), "missing period mean")
s_fut <- experience_panel_new(kn, c("Z1", "Z1"), c(2020, 2021), c(50, 50), c(0.2, 0.6), period_means = c("2021" = 0.75))
near(s_fut$response[1], 0.4, abs = 1e-15)
near(s_fut$response[2], 0.8, abs = 1e-15)

# Constant training feature -> sd == 0 and NaN standardization in train and score_new.
cp6 <- experience_panel(c("A", "B", "C"), c(2020, 2020, 2020), c(6, 6, 6), c(0.5, 0.6, 0.7), c(TRUE, TRUE, TRUE))
stopifnot(cp6$standardization$log_exposure$sd == 0, all(is.nan(cp6$log_exposure_std)))
cp6_new <- experience_panel_new(cp6, "Z", 2021, 12, 0.5)
stopifnot(is.nan(cp6_new$log_exposure_std[1]))

# Explicit period_means override covers zero observed training mean without breaking other periods.
ov_p <- experience_panel(
  c("A", "A"), c(1, 2), c(10, 10), c(0, 1), c(TRUE, TRUE),
  calendar_normalization = TRUE, period_means = c("1" = 0.5)
)
near(ov_p$period_means[["1"]], 0.5, abs = 1e-15)
near(ov_p$period_means[["2"]], 1.0, abs = 1e-15)
near(ov_p$response[1], 0.0, abs = 1e-15)
near(ov_p$response[2], 1.0, abs = 1e-15)
ov_new <- experience_panel_new(ov_p, c("Z", "Z"), c(1, 2), c(10, 10), c(0.25, 0.5))
near(ov_new$response[1], 0.5, abs = 1e-15)
near(ov_new$response[2], 0.5, abs = 1e-15)
near(ov_new$past_average[2], 0.5, abs = 1e-15)
expect_error_like(
  experience_panel(c("A", "A"), c(1, 2), c(10, 10), c(0, 1), c(TRUE, TRUE), calendar_normalization = TRUE),
  "positive"
)
expect_error_like(
  experience_panel(
    c("A", "A"), c(1, 2), c(10, 10), c(0, 1), c(TRUE, TRUE),
    calendar_normalization = TRUE, period_means = c("1" = 0)
  ),
  "positive"
)

# Normalized Gini under extreme exposure ratios [1, 1, 1e16]: exact -1.0 / +1.0.
g_rev <- score_predictions(c("A", "B", "C"), c(1, 2, 3), c(3, 2, 1), c(1, 1, 1e16), n_draws = 0)
g_perf <- score_predictions(c("A", "B", "C"), c(1, 2, 3), c(1, 2, 3), c(1, 1, 1e16), n_draws = 0)
near(g_rev$overall$normalized_gini$estimate, -1.0, abs = 1e-12)
near(g_perf$overall$normalized_gini$estimate, 1.0, abs = 1e-12)

# Identical lag rates 0.1 with lag exposures [1, 3, 1] -> exact 0.1 past_average & NaN signal_check.
sc_p <- experience_panel(
  c("A", "A", "B", "B", "C", "C"),
  c(1, 2, 1, 2, 1, 2),
  c(1, 1, 3, 1, 1, 1),
  c(0.1, 1, 0.1, 2, 0.1, 4),
  c(FALSE, TRUE, FALSE, TRUE, FALSE, TRUE),
  input = "ratio", max_lags = 3, exposure_bands = 1
)
stopifnot(identical(sc_p$past_average[c(2, 4, 6)], c(0.1, 0.1, 0.1)))
sig_c <- signal_check(sc_p, training_only = TRUE)
stopifnot(is.nan(sig_c$overall$slope), is.nan(sig_c$overall$r_squared))

vc_p <- experience_panel(
  c("A", "A", "B", "B", "C", "C"),
  c(1, 2, 1, 2, 1, 2),
  c(1, 1, 3, 1, 1, 1),
  c(0.1, 1.2, 0.2, 1.4, 0.4, 1.8),
  c(FALSE, TRUE, FALSE, TRUE, FALSE, TRUE),
  input = "ratio", max_lags = 3, exposure_bands = 1
)
sig_v <- signal_check(vc_p, training_only = TRUE)
near(sig_v$overall$slope, 2.0, rel = 1e-12)
near(sig_v$overall$r_squared, 1.0, rel = 1e-12)

# Available-history contract: earlier known is_train=FALSE row populates lag;
# omitting a withheld period in experience_panel_new leaves that calendar lag missing without shifting older lags.
hp <- experience_panel(
  c("A", "A", "A"), c(2000, 2001, 2002), c(100, 100, 100), c(0.4, 0.6, 0.8),
  c(FALSE, TRUE, TRUE), input = "ratio", max_lags = 3
)
stopifnot(identical(as.logical(hp$lag_present[2, ]), c(TRUE, FALSE, FALSE)))
near(hp$lag_ratios[2, 1], 0.4, abs = 1e-15)
sg <- experience_panel_new(hp, c("A", "A"), c(2001, 2003), c(100, 100), c(0.6, 0.9))
stopifnot(identical(as.logical(sg$lag_present[2, ]), c(FALSE, TRUE, FALSE)))
stopifnot(is.nan(sg$lag_ratios[2, 1]))
near(sg$lag_ratios[2, 2], 0.6, abs = 1e-15)

cat("models_logistic_credibility R tests passed\n")
