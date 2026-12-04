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

# The joint gamma fit (#1234) ------------------------------------------------

.check_panel <- function(panel) {
  if (!inherits(panel, "experience_panel")) {
    stop("panel must be an experience_panel from experience_panel()", call. = FALSE)
  }
  panel
}

.decay_spec <- function(decay_features) {
  if (is.null(decay_features)) {
    return(character())
  }
  .check_char_vec(decay_features, "decay_features")
}

.prior_spec <- function(priors) {
  out <- list(preset = "", keys = character(), means = double(), sds = double())
  if (is.null(priors)) {
    return(out)
  }
  if (is.character(priors) && length(priors) == 1L && !is.na(priors)) {
    out$preset <- priors
    return(out)
  }
  if (!is.list(priors) || is.null(names(priors)) || any(names(priors) == "")) {
    stop(
      "priors must be NULL, a preset name, or a named list of c(mean, sd) pairs",
      call. = FALSE
    )
  }
  for (key in names(priors)) {
    value <- priors[[key]]
    if (key == "preset") {
      out$preset <- as.character(value)
    } else if (is.null(value)) {
      out$keys <- c(out$keys, key)
      out$means <- c(out$means, NaN)
      out$sds <- c(out$sds, NaN)
    } else {
      if (!is.numeric(value) || length(value) != 2L) {
        stop(sprintf("the prior for %s must be c(mean, sd) or NULL", key), call. = FALSE)
      }
      out$keys <- c(out$keys, key)
      out$means <- c(out$means, as.double(value[[1L]]))
      out$sds <- c(out$sds, as.double(value[[2L]]))
    }
  }
  out
}

.bound_spec <- function(bounds) {
  if (is.null(bounds)) {
    return(list(classes = character(), lower = double(), upper = double()))
  }
  if (!is.list(bounds) || is.null(names(bounds))) {
    stop("bounds must be a named list of c(lower, upper) pairs by class", call. = FALSE)
  }
  list(
    classes = names(bounds),
    lower = vapply(bounds, function(b) as.double(b[[1L]]), 0),
    upper = vapply(bounds, function(b) as.double(b[[2L]]), 0)
  )
}

.components_df <- function(c) {
  as.data.frame(c, stringsAsFactors = FALSE)
}

#' Logistic credibility with temporal decay: the joint fit
#'
#' Fits the model of Morris (2026) on an [experience_panel()]: the credibility
#' weight `Z = logistic(z . x)` (`Z = 0` without lookback exposure), the
#' exponentially decayed experience with `logit(lambda) = d . x` and a fixed or
#' log-linear complement, blended arithmetically `(1 - Z) mu + Z f` or
#' geometrically `mu^(1 - Z) f^Z` (the same decayed rate `f`, floored at
#' `1e-8` before its logarithm), as the mean of a likelihood: by default an
#' exposure-weighted gamma with one `log_shape`, otherwise a Tweedie of given
#' power, a Poisson or a negative binomial (`family`), with constant
#' dispersion or `log_shape = phi0 + phi1 * log(E)` (`dispersion`). Case
#' weights of the gamma and Tweedie are `E^weight_exponent` normalised to
#' mean 1 on the training rows; count rows have weight 1. Without priors the fit is maximum likelihood; with
#' priors it is the posterior mode (MAP). The search is bounded projected
#' Newton on analytic gradients from several seeded starts (the nested
#' Buhlmann-Straub values first). Standard errors are account-clustered
#' sandwich ones, `NaN` for fixed parameters and parameters at a bound. The
#' method and formulas are documented in the
#' [Rust reference](https://docs.rs/prospicio-glm/latest/prospicio_glm/logistic_credibility/struct.LogisticCredibility.html).
#'
#' `logistic_credibility_predictive()`, `logistic_credibility_quantiles()`
#' and `logistic_credibility_coverage()` give each row's predictive
#' distribution at the fitted parameters, its quantiles and the held-out
#' coverage of its intervals overall and by exposure band;
#' `logistic_credibility_profile()` a profile-likelihood interval (for a
#' decay parameter, whose Hessian interval fails near its bounds).
#' `logistic_credibility_predict()` scores the rows of a panel built with the
#' training standardisation ([experience_panel_new()]) or the training panel:
#' a row without history takes `Z = 0` and the complement.
#' `logistic_credibility_lrt()` compares a fit with a restricted fit of a
#' nested model on the same estimation rows. It stops unless both fits
#' converged without priors, use the same rows (in any order), responses,
#' case weights, histories and values of the features and bands either model
#' reads (a column fixed at 0 is not read), neither design is aliased or
#' unidentified on the rows each part acts on (a repeated column, a free
#' coefficient that moves no row's mean anywhere in the family, such as `Z` on
#' rows without history or where the complement and the historical rate are
#' one constant on the row, the complement fixed or its free columns all 0
#' there (such as another band's indicator), or a decay with one usable lag,
#' or a free column whose design entry is exactly 0 on every row its part acts
#' on, such as `z.period` when `Z` acts only on rows at the training mean
#' period, or a free intercept with
#' every band free; a fixed part that moves no row is ignored), and the whole
#' restricted family lies in the full one, judged on what the likelihood
#' reads: the levels `intercept + band` of each band in the rows (and the
#' intercept for rows without a band), and their differences, must stay
#' within what the full model's bounds and fixed values allow (fixed values
#' as points, free ones over their bounds, infinite ones included); other
#' coefficients map by name. An absent column takes zero. A fixed continuous
#' offset also takes zero when its design entry is exactly zero on every row
#' where the component acts in either fit. No decay (`lambda = 1`) against a decay bounded above, as
#' under the default bounds, is refused. The p-value is approximate under
#' unequal case weights (a relative spread above `1e-12`) and on a boundary.
#' `logistic_credibility_evaluate()` gives the weighted
#' log-likelihood and the per-row components at given parameters.
#'
#' @param panel An `experience_panel` from [experience_panel()].
#' @param blend `"arithmetic"` or `"geometric"`.
#' @param complement `"loglinear"` or `"fixed"` (the complement per row in
#'   `fixed_complement`, on the panel's modelling scale).
#' @param complement_features,z_features Character vectors of design columns:
#'   `"intercept"` and feature names (`log_lookback_exposure`,
#'   `log_exposure`, `lag_count`, `prior_periods`, `cv`, `period`,
#'   `log_account_mean_exposure`, `band:<label>`).
#' @param decay_features `"scalar"`, `"continuous"`, `"bands"` (one level per
#'   exposure band), a character vector of design columns, or `NULL` (or
#'   `"none"`) for `lambda = 1`.
#' @param weight_exponent The exponent `omega` of the case weights.
#' @param priors `NULL` (maximum likelihood), a preset (`"listing_2"`,
#'   `"listing_4"`, `"companion_map"`) or a named list of `c(mean, sd)` pairs
#'   by class (`complement_intercept`, `complement_slope`, `z_intercept`,
#'   `z_slope`, `log_shape`, `log_shape_slope`, `decay_level`, `decay_slope`)
#'   or parameter name,
#'   with an optional `preset` entry to start from, and `log_shape_gamma`:
#'   `c(shape, rate)` of a gamma prior on the natural shape `exp(log_shape)`,
#'   applied on `log_shape` with its Jacobian, in place of a normal prior
#'   there. `"listing_2"` puts brms's default `Gamma(0.01, 0.01)` there; a
#'   normal prior given for `log_shape` replaces it.
#' @param bounds Optional named list of `c(lower, upper)` by class
#'   (the classes of `priors`).
#' @param fixed Optional named numeric vector of parameters held at values.
#' @param fixed_complement Complement per panel row for `complement = "fixed"`.
#' @param n_starts,seed Number of starts and the seed of the uniform starts.
#' @param tolerance,max_iterations Convergence tolerance and Newton iterations
#'   per start.
#' @param family Likelihood of the response: `"gamma"` (the default, #1234),
#'   `"tweedie"` (loss ratios with zero years; needs `power`), `"poisson"` or
#'   `"negative_binomial"` (claim counts of a panel built with
#'   `input = "count"`, mean `E * rate`, every row at weight 1).
#' @param power The Tweedie's variance power, `1 < p < 2`; required for
#'   `family = "tweedie"` and refused otherwise. Its `log_shape` is
#'   `-log(phi)`, the gamma's log shape at `p = 2`.
#' @param dispersion `"constant"` or `"by_exposure"`: the log shape
#'   `phi0 + phi1 * log(E)` on the raw exposure, with the parameters
#'   `log_shape` (the log shape at the training mean of `log(E)`) and
#'   `log_shape.log_exposure` (`phi1`; 1 is the Buhlmann-Straub variance
#'   `Var ~ 1 / E`). Not for the Poisson.
#' @param fit,full,restricted Fits from `logistic_credibility()`.
#' @param params Numeric vector of parameters in the order of the fit's names.
#' @param level Nominal coverage of the predictive or profile interval.
#' @param probs Probabilities of the predictive quantiles, in `(0, 1)`.
#' @param rows Logical vector, one per panel row: the rows to score
#'   (typically the held-out rows).
#' @param name The parameter to profile (a name of `fit$coefficients`).
#' @returns `logistic_credibility()`: a list of class
#'   `logistic_credibility_fit` with `coefficients`, `standard_errors`,
#'   `model_standard_errors`, `covariance`, `fixed`, `at_bound`,
#'   `log_likelihood`, `log_prior`, `log_posterior`, `n_obs`, `n_accounts`,
#'   `n_estimated`, `converged`, `iterations`, `gradient_norm`,
#'   `raw_z_coefficients`, `starts` and `components` (a data frame of `z`,
#'   `complement`, `experience`, `decay`, `rate`, `absolute_rate`,
#'   `implied_k`, `effective_lookback` and `mean_memory` per panel row).
#'   `logistic_credibility_predict()`: such a data frame.
#'   `logistic_credibility_lrt()`: a list of `statistic`, `df`, `p_value`,
#'   `weighted` and `boundary` (the p-value is approximate when either flag
#'   is `TRUE`).
#'   `logistic_credibility_evaluate()`: a list of `log_likelihood` and
#'   `components`.
#'   `logistic_credibility_predictive()`: a data frame of `mean`, `shape`,
#'   `lower`, `upper` and `observed` per panel row (the predictive
#'   distribution at the fitted parameters, taken as known, and its
#'   equal-tailed interval; the target is the response for the gamma and
#'   Tweedie and the count for the count families, attributes `level` and
#'   `target`; `NA` where a row has no positive exposure or rate; a gamma
#'   interval never covers a zero response).
#'   `logistic_credibility_quantiles()`: a matrix of quantiles, one row per
#'   panel row and one column per probability.
#'   `logistic_credibility_coverage()`: a list of `level`, `n`, `covered`,
#'   `rate` and `bands` (a data frame of the same by exposure band); a row is
#'   covered when `lower <= observed <= upper`.
#'   `logistic_credibility_profile()`: a list of `name`, `estimate`, `level`,
#'   `lower`, `upper`, `lower_open`, `upper_open` (an end at the parameter's
#'   bound, not crossed), `weighted` (unequal case weights: approximate) and
#'   `evaluations`: the profile-likelihood interval, where twice the drop of
#'   the log-likelihood maximised over the other parameters reaches the
#'   chi-square(1) quantile; refused for fits with priors.
#'   The fit also carries `family`, `power`, `dispersion` and
#'   `dispersion_coefficients` (`phi0`, `phi1` of `log_shape = phi0 + phi1 *
#'   log(E)`, `phi1 = 0` under constant dispersion, `NULL` for the Poisson).
#' @export
#' @examples
#' accounts <- rep(c("A", "B", "C", "D", "E", "F"), each = 4)
#' periods <- rep(2000:2003, times = 6)
#' exposure <- c(100, 110, 120, 130, 300, 310, 320, 330, 900, 950, 1000, 1050,
#'               150, 160, 170, 180, 600, 620, 640, 660, 2000, 2100, 2200, 2300)
#' ratios <- c(0.9, 0.8, 1.0, 0.95, 0.6, 0.7, 0.65, 0.7, 0.75, 0.72, 0.78, 0.74,
#'             1.1, 1.2, 1.0, 1.15, 0.5, 0.55, 0.6, 0.52, 0.7, 0.71, 0.69, 0.7)
#' panel <- experience_panel(accounts, periods, exposure, ratios,
#'                           is_train = periods > 2000, max_lags = 3)
#' fit <- logistic_credibility(panel, n_starts = 2)
#' fit$coefficients
#' # Exposure-dependent dispersion, unweighted, and held-out coverage.
#' fit2 <- logistic_credibility(panel, n_starts = 2, weight_exponent = 0,
#'                              dispersion = "by_exposure")
#' fit2$dispersion_coefficients
#' logistic_credibility_coverage(fit2, panel, rows = periods == 2003)$rate
logistic_credibility <- function(panel, blend = c("arithmetic", "geometric"),
                                 complement = c("loglinear", "fixed"),
                                 complement_features = c("intercept", "log_exposure"),
                                 z_features = c("intercept", "log_lookback_exposure"),
                                 decay_features = "scalar", weight_exponent = 1,
                                 priors = NULL, bounds = NULL, fixed = NULL,
                                 fixed_complement = NULL, n_starts = 5, seed = 48,
                                 tolerance = 1e-8, max_iterations = 200,
                                 family = c("gamma", "tweedie", "poisson", "negative_binomial"),
                                 power = NULL, dispersion = c("constant", "by_exposure")) {
  .check_panel(panel)
  blend <- match.arg(blend)
  complement <- match.arg(complement)
  family <- match.arg(family)
  dispersion <- match.arg(dispersion)
  pr <- .prior_spec(priors)
  bd <- .bound_spec(bounds)
  if (!is.null(fixed) && (!is.numeric(fixed) || is.null(names(fixed)))) {
    stop("fixed must be a named numeric vector", call. = FALSE)
  }
  ptr <- rust_result(logistic_credibility_rust(
    panel$.ptr,
    family,
    .power_spec(power),
    dispersion,
    blend,
    complement,
    .check_char_vec(complement_features, "complement_features"),
    .check_char_vec(z_features, "z_features"),
    .decay_spec(decay_features),
    .check_scalar_num(weight_exponent, "weight_exponent"),
    pr$preset,
    pr$keys,
    pr$means,
    pr$sds,
    bd$classes,
    bd$lower,
    bd$upper,
    if (is.null(fixed)) character() else names(fixed),
    if (is.null(fixed)) double() else as.double(fixed),
    if (is.null(fixed_complement)) double() else as.double(fixed_complement),
    .check_scalar_num(n_starts, "n_starts"),
    .check_scalar_num(seed, "seed"),
    .check_scalar_num(tolerance, "tolerance"),
    .check_scalar_num(max_iterations, "max_iterations")
  ))
  .logistic_credibility_fit(ptr)
}

# The R fit object from a `LogisticCredibilityFitPtr`.
.logistic_credibility_fit <- function(ptr) {
  v <- ptr$values()
  p <- length(v$names)
  cov <- v$covariance
  dimnames(cov) <- list(v$names, v$names)
  structure(
    list(
      family = v$family,
      power = if (is.na(v$power)) NULL else v$power,
      dispersion = v$dispersion,
      dispersion_coefficients = if (anyNA(v$dispersion_coefficients)) NULL else
        stats::setNames(v$dispersion_coefficients, c("phi0", "phi1")),
      coefficients = stats::setNames(v$params, v$names),
      standard_errors = stats::setNames(v$standard_errors, v$names),
      model_standard_errors = stats::setNames(v$model_standard_errors, v$names),
      covariance = cov,
      fixed = stats::setNames(v$fixed, v$names),
      at_bound = stats::setNames(v$at_bound, v$names),
      log_likelihood = v$log_likelihood,
      log_prior = v$log_prior,
      log_posterior = v$log_posterior,
      n_obs = v$n_obs,
      n_accounts = v$n_accounts,
      n_estimated = v$n_estimated,
      converged = v$converged,
      iterations = v$iterations,
      gradient_norm = v$gradient_norm,
      raw_z_coefficients = if (anyNA(v$raw_z_coefficients)) NULL else
        stats::setNames(v$raw_z_coefficients, c("a", "b")),
      starts = as.data.frame(v$starts, stringsAsFactors = FALSE),
      components = .components_df(v$components),
      n_params = p,
      .ptr = ptr
    ),
    class = "logistic_credibility_fit"
  )
}

#' @rdname logistic_credibility
#' @export
logistic_credibility_predict <- function(fit, panel, fixed_complement = NULL) {
  if (!inherits(fit, "logistic_credibility_fit")) {
    stop("fit must come from logistic_credibility()", call. = FALSE)
  }
  .check_panel(panel)
  fc <- if (is.null(fixed_complement)) double() else as.double(fixed_complement)
  .components_df(rust_result(fit$.ptr$predict(panel$.ptr, fc)))
}

#' @rdname logistic_credibility
#' @export
logistic_credibility_predictive <- function(fit, panel, level = 0.95, fixed_complement = NULL) {
  .check_fit(fit)
  .check_panel(panel)
  fc <- if (is.null(fixed_complement)) double() else as.double(fixed_complement)
  r <- rust_result(fit$.ptr$predictive(panel$.ptr, .check_scalar_num(level, "level"), fc))
  out <- data.frame(mean = r$mean, shape = r$shape, lower = r$lower, upper = r$upper,
                    observed = r$observed)
  attr(out, "level") <- r$level
  attr(out, "target") <- r$target
  out
}

#' @rdname logistic_credibility
#' @export
logistic_credibility_quantiles <- function(fit, panel, probs, fixed_complement = NULL) {
  .check_fit(fit)
  .check_panel(panel)
  probs <- as.double(probs)
  fc <- if (is.null(fixed_complement)) double() else as.double(fixed_complement)
  q <- rust_result(fit$.ptr$predictive_quantiles(panel$.ptr, probs, fc))
  m <- matrix(q, ncol = length(probs), byrow = TRUE)
  colnames(m) <- format(probs)
  m
}

#' @rdname logistic_credibility
#' @export
logistic_credibility_coverage <- function(fit, panel, rows, level = 0.95,
                                          fixed_complement = NULL) {
  .check_fit(fit)
  .check_panel(panel)
  if (!is.logical(rows)) stop("rows must be a logical vector", call. = FALSE)
  fc <- if (is.null(fixed_complement)) double() else as.double(fixed_complement)
  r <- rust_result(fit$.ptr$coverage(panel$.ptr, rows, .check_scalar_num(level, "level"), fc))
  r$bands <- as.data.frame(r$bands, stringsAsFactors = FALSE)
  r
}

#' @rdname logistic_credibility
#' @export
logistic_credibility_profile <- function(fit, panel, name, level = 0.95) {
  .check_fit(fit)
  .check_panel(panel)
  if (!is.character(name) || length(name) != 1L) {
    stop("name must be one parameter name", call. = FALSE)
  }
  rust_result(fit$.ptr$profile(panel$.ptr, name, .check_scalar_num(level, "level")))
}

.check_fit <- function(fit) {
  if (!inherits(fit, "logistic_credibility_fit")) {
    stop("fit must come from logistic_credibility()", call. = FALSE)
  }
}

.power_spec <- function(power) {
  if (is.null(power)) NaN else .check_scalar_num(power, "power")
}

#' @rdname logistic_credibility
#' @export
logistic_credibility_lrt <- function(full, restricted) {
  if (!inherits(full, "logistic_credibility_fit") ||
      !inherits(restricted, "logistic_credibility_fit")) {
    stop("full and restricted must come from logistic_credibility()", call. = FALSE)
  }
  rust_result(full$.ptr$lrt(restricted$.ptr))
}

#' @rdname logistic_credibility
#' @export
logistic_credibility_evaluate <- function(panel, params,
                                          blend = c("arithmetic", "geometric"),
                                          complement = c("loglinear", "fixed"),
                                          complement_features = c("intercept", "log_exposure"),
                                          z_features = c("intercept", "log_lookback_exposure"),
                                          decay_features = "scalar", weight_exponent = 1,
                                          fixed_complement = NULL,
                                          family = c("gamma", "tweedie", "poisson",
                                                     "negative_binomial"),
                                          power = NULL,
                                          dispersion = c("constant", "by_exposure")) {
  .check_panel(panel)
  blend <- match.arg(blend)
  complement <- match.arg(complement)
  family <- match.arg(family)
  dispersion <- match.arg(dispersion)
  r <- rust_result(logistic_credibility_evaluate_rust(
    panel$.ptr,
    as.double(params),
    family,
    .power_spec(power),
    dispersion,
    blend,
    complement,
    .check_char_vec(complement_features, "complement_features"),
    .check_char_vec(z_features, "z_features"),
    .decay_spec(decay_features),
    .check_scalar_num(weight_exponent, "weight_exponent"),
    if (is.null(fixed_complement)) double() else as.double(fixed_complement)
  ))
  list(
    names = r$names,
    log_likelihood = r$log_likelihood,
    components = .components_df(r$components)
  )
}
