# Models lane: logistic credibility experience panel, held-out scoring,
# account-level bootstrap intervals and pre-modelling signal check (Morris 2026,
# issue #1233), over crates/prospicio-r/src/logistic_credibility.rs.

.check_flag <- function(x, name) {
  if (!is.logical(x) || length(x) != 1L || is.na(x)) {
    stop(sprintf("%s must be a single non-missing logical (TRUE or FALSE)", name), call. = FALSE)
  }
  x
}

.check_calendar_normalization <- function(x) {
  if (is.logical(x)) {
    if (length(x) != 1L || is.na(x)) {
      stop(
        'calendar_normalization must be TRUE, FALSE, or one of "none", "training_only", "retrospective"',
        call. = FALSE
      )
    }
    return(if (x) "training_only" else "none")
  }
  if (is.character(x) && length(x) == 1L && !is.na(x)) {
    if (x %in% c("none", "training_only", "retrospective")) {
      return(x)
    }
  }
  stop(
    'calendar_normalization must be TRUE, FALSE, or one of "none", "training_only", "retrospective"',
    call. = FALSE
  )
}

.check_scalar_num <- function(x, name) {
  if (!is.numeric(x) || length(x) != 1L || is.na(x)) {
    stop(sprintf("%s must be a single non-missing numeric value", name), call. = FALSE)
  }
  as.double(x)
}

.check_char_vec <- function(x, name) {
  if (anyNA(x)) {
    stop(sprintf("%s must not contain NA", name), call. = FALSE)
  }
  as.character(x)
}

.unpack_period_means <- function(period_means) {
  if (is.null(period_means)) {
    return(list(periods = double(), values = double()))
  }
  if (!is.numeric(period_means) || is.null(names(period_means))) {
    stop("period_means must be a named numeric vector keyed by period", call. = FALSE)
  }
  if (anyNA(names(period_means)) || anyNA(period_means)) {
    stop("period_means must not contain NA names or values", call. = FALSE)
  }
  pm_periods <- suppressWarnings(as.double(names(period_means)))
  if (anyNA(pm_periods)) {
    stop("period_means names must parse as integer periods", call. = FALSE)
  }
  list(periods = pm_periods, values = as.double(period_means))
}

.format_panel_out <- function(ptr) {
  out <- ptr$values()
  out$period_means <- if (length(out$period_mean_periods)) {
    stats::setNames(out$period_mean_values, as.character(out$period_mean_periods))
  } else {
    stats::setNames(double(), character())
  }
  out$period_mean_periods <- NULL
  out$period_mean_values <- NULL
  out$standardization$account_mean_exposures <- stats::setNames(
    out$standardization$account_mean_exposures,
    out$standardization$account_names
  )
  out$standardization$account_names <- NULL
  out$standardization$period_means <- if (length(out$standardization$period_mean_periods)) {
    stats::setNames(
      out$standardization$period_mean_values,
      as.character(out$standardization$period_mean_periods)
    )
  } else {
    stats::setNames(double(), character())
  }
  out$standardization$period_mean_periods <- NULL
  out$standardization$period_mean_values <- NULL
  out$.ptr <- ptr
  structure(out, class = "experience_panel")
}

.band_rows_df <- function(items) {
  if (!length(items)) {
    return(data.frame(
      band = character(),
      slope = double(),
      intercept = double(),
      r_squared = double(),
      n_obs = double(),
      total_exposure = double(),
      stringsAsFactors = FALSE
    ))
  }
  data.frame(
    band = vapply(items, `[[`, "", "band"),
    slope = vapply(items, `[[`, 0, "slope"),
    intercept = vapply(items, `[[`, 0, "intercept"),
    r_squared = vapply(items, `[[`, 0, "r_squared"),
    n_obs = vapply(items, `[[`, 0, "n_obs"),
    total_exposure = vapply(items, `[[`, 0, "total_exposure"),
    stringsAsFactors = FALSE
  )
}

#' Experience panel for logistic credibility
#'
#' Builds an account-period experience panel with time-aligned lookback lags
#' (`t - 1` to `t - max_lags`), keeping ratio, loss-amount and claim-count
#' inputs distinct, distinguishing missing periods from explicit zero-loss
#' years, retaining one-lag observations and zero-exposure rows, and computing
#' all standardisation constants and exposure-band breaks on explicit training
#' rows only (Morris, 2026). The method and formulas are documented in the
#' [Rust reference](https://docs.rs/prospicio-glm/latest/prospicio_glm/logistic_credibility/struct.ExperiencePanel.html).
#'
#' `experience_panel_new()` scores new observations (including unseen accounts)
#' using a training panel's stored standardisation constants. Time-aligned lags
#' `t - k` are recomputed solely from the caller-supplied rows (any prior
#' training or historical observations needed as lags must be supplied by the
#' caller): including an earlier known observation makes it a lag, whereas
#' omitting a withheld observation leaves that calendar lag missing
#' (`lag_present = FALSE`, `lag_ratio = NaN`) without shifting older lags.
#' `ewma_experience()` computes the arithmetic exposure-weighted EWMA experience
#' at a scalar decay rate `decay` in `[0, 1]`.
#'
#' @param accounts Character vector of account identifiers.
#' @param periods Integer or whole-number numeric vector of periods (e.g.
#'   accident years).
#' @param exposure Non-negative numeric vector of exposures.
#' @param values Non-negative numeric vector of loss ratios, loss amounts or
#'   claim counts, interpreted according to `input`.
#' @param is_train Logical vector naming the training rows that enter
#'   standardisation, exposure-band breaks and training-only period means.
#'   Time-aligned lags `t - k` read all earlier observations of the same account
#'   present in the table (such as pre-training warmup years with
#'   `is_train = FALSE`); omit concealed earlier outcomes from the training
#'   table if running a nonchronological within-account holdout.
#' @param input One of `"ratio"`, `"amount"`, or `"count"`.
#' @param max_lags Lookback window `W` (default `7`).
#' @param calendar_normalization Logical (`FALSE` / `TRUE`) or one of `"none"`,
#'   `"training_only"`, `"retrospective"`. `TRUE` / `"training_only"` fits
#'   period means strictly from training rows and reuses them for known periods
#'   (requiring explicit `period_means` for non-training or future periods);
#'   `"retrospective"` explicitly enables Morris (2026, Section 3.1) Option B
#'   across all rows in the panel.
#' @param exposure_bands Number of account-size exposure bands (default `3`,
#'   terciles `Small`, `Mid`, `Large`).
#' @param period_means Optional named numeric vector of explicit period
#'   normalisers (names are integer periods) extending or overriding fitted
#'   means when `calendar_normalization` is active. Required for unseen/future
#'   periods in `experience_panel_new()` and non-training periods in
#'   `"training_only"` mode.
#' @param panel An `experience_panel` returned by `experience_panel()`.
#' @param decay Scalar temporal decay parameter in `[0, 1]`.
#' @returns `experience_panel()` and `experience_panel_new()` return an object
#'   of class `experience_panel` containing the aligned lag matrices, lookback
#'   features (`cv` is `NaN` for `< 2` positive-exposure lags, including
#'   retained one-lag rows), training-standardised covariates, exposure-band
#'   labels and `standardization`. `ewma_experience()` returns a numeric vector.
#' @export
#' @examples
#' panel <- experience_panel(
#'   accounts = c("A", "A", "B", "B"),
#'   periods = c(2020, 2021, 2020, 2021),
#'   exposure = c(100, 120, 300, 320),
#'   values = c(60, 72, 240, 256),
#'   is_train = c(FALSE, TRUE, FALSE, TRUE),
#'   input = "amount",
#'   max_lags = 3
#' )
#' panel$past_average
experience_panel <- function(accounts, periods, exposure, values, is_train,
                             input = c("ratio", "amount", "count"),
                             max_lags = 7, calendar_normalization = FALSE,
                             exposure_bands = 3, period_means = NULL) {
  input <- match.arg(input)
  cal_mode <- .check_calendar_normalization(calendar_normalization)
  pm <- .unpack_period_means(period_means)
  ptr <- rust_result(experience_panel_rust(
    .check_char_vec(accounts, "accounts"),
    as.double(periods),
    as.double(exposure),
    as.double(values),
    as.logical(is_train),
    input,
    .check_scalar_num(max_lags, "max_lags"),
    cal_mode,
    .check_scalar_num(exposure_bands, "exposure_bands"),
    pm$periods,
    pm$values
  ))
  .format_panel_out(ptr)
}

#' @rdname experience_panel
#' @export
experience_panel_new <- function(panel, accounts, periods, exposure, values,
                                 input = NULL, period_means = NULL) {
  if (!inherits(panel, "experience_panel")) {
    stop("panel must be an experience_panel from experience_panel()", call. = FALSE)
  }
  input_str <- if (is.null(input)) "" else match.arg(input, c("ratio", "amount", "count"))
  pm <- .unpack_period_means(period_means)
  ptr <- rust_result(panel$.ptr$score_new(
    .check_char_vec(accounts, "accounts"),
    as.double(periods),
    as.double(exposure),
    as.double(values),
    input_str,
    pm$periods,
    pm$values
  ))
  .format_panel_out(ptr)
}

#' @rdname experience_panel
#' @export
ewma_experience <- function(panel, decay) {
  if (!inherits(panel, "experience_panel")) {
    stop("panel must be an experience_panel from experience_panel()", call. = FALSE)
  }
  rust_result(panel$.ptr$ewma_experience(.check_scalar_num(decay, "decay")))
}

#' Held-out scoring, calibration slope and historical signal check
#'
#' Exposure-weighted scoring and diagnostics for logistic credibility (Morris,
#' 2026):
#'
#' - `weighted_mse()` computes exposure-weighted MSE on the loss-ratio scale
#'   (`scale = "ratio"`) or log loss-ratio scale (`scale = "log"`).
#' - `calibration_slope()` computes the exposure-weighted WLS regression of
#'   `actual` on `predicted`, overall and optionally by band.
#' - `score_predictions()` computes `wMSE`, `log-wMSE`, normalised Gini,
#'   calibration slope and optional relative `wMSE` change against `reference`,
#'   overall and by band, with seeded account-level pairs bootstrap intervals.
#' - `signal_check()` regresses next-period ratio on the flat (`lambda = 1`)
#'   exposure-weighted past average, overall and by exposure band.
#'
#' @param actual Numeric vector of observed loss ratios or rates.
#' @param predicted Numeric vector of predicted loss ratios or rates.
#' @param exposure Non-negative numeric vector of exposure weights.
#' @param scale `"ratio"` or `"log"`.
#' @param bands Optional character vector of band labels per row.
#' @param accounts Character vector of account identifiers (bootstrap resampling
#'   unit).
#' @param reference Optional numeric vector of comparator predictions for paired
#'   relative `wMSE` change.
#' @param n_draws Number of account-level bootstrap replications (default `2000`;
#'   `0` for point estimates only).
#' @param level Nominal percentile interval level in `(0, 1)` (default `0.90`).
#' @param seed Reproducible RNG seed (default `0`).
#' @param panel An `experience_panel` returned by [experience_panel()].
#' @param training_only Logical; if `TRUE` (default), restrict `signal_check()`
#'   to training rows.
#' @returns `weighted_mse()`: a scalar double. `calibration_slope()` and
#'   `signal_check()`: a list with `overall` (a list) and `by_band` (a data
#'   frame). `score_predictions()`: a list with `overall`, `by_band`, `level`,
#'   `n_draws`, `n_accounts` and `seed`.
#' @export
#' @examples
#' weighted_mse(c(0.5, 0.7), c(0.55, 0.65), c(100, 200))
#' calibration_slope(c(0.5, 0.7, 0.9), c(0.52, 0.68, 0.88), c(10, 20, 30))
weighted_mse <- function(actual, predicted, exposure, scale = c("ratio", "log")) {
  scale <- match.arg(scale)
  rust_result(weighted_mse_rust(
    as.double(actual),
    as.double(predicted),
    as.double(exposure),
    scale
  ))
}

#' @rdname weighted_mse
#' @export
calibration_slope <- function(actual, predicted, exposure, bands = NULL) {
  b <- if (is.null(bands)) character() else .check_char_vec(bands, "bands")
  r <- rust_result(calibration_slope_rust(
    as.double(actual),
    as.double(predicted),
    as.double(exposure),
    b
  ))
  list(overall = r$overall, by_band = .band_rows_df(r$by_band))
}

#' @rdname weighted_mse
#' @export
score_predictions <- function(accounts, actual, predicted, exposure,
                              bands = NULL, reference = NULL,
                              n_draws = 2000, level = 0.90, seed = 0) {
  b <- if (is.null(bands)) character() else .check_char_vec(bands, "bands")
  ref <- if (is.null(reference)) double() else as.double(reference)
  rust_result(score_predictions_rust(
    .check_char_vec(accounts, "accounts"),
    as.double(actual),
    as.double(predicted),
    as.double(exposure),
    b,
    ref,
    .check_scalar_num(n_draws, "n_draws"),
    .check_scalar_num(level, "level"),
    .check_scalar_num(seed, "seed")
  ))
}

#' @rdname weighted_mse
#' @export
signal_check <- function(panel, training_only = TRUE) {
  if (!inherits(panel, "experience_panel")) {
    stop("panel must be an experience_panel from experience_panel()", call. = FALSE)
  }
  r <- rust_result(panel$.ptr$signal_check(.check_flag(training_only, "training_only")))
  list(overall = r$overall, by_band = .band_rows_df(r$by_band))
}
