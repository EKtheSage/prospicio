# The Pareto family for treaty pricing, and claim counts by dispersion
# (docs/design/pareto.md). S7 classes over the Rust objects, as in
# distributions.R.

# A truncation of NULL is passed to Rust as Inf ("none").
truncation_arg <- function(truncation) {
  if (is.null(truncation)) Inf else as.double(truncation)
}

# Optional per-loss vectors are passed to Rust as empty vectors when NULL.
optional_arg <- function(x) if (is.null(x)) double() else as.double(x)

#' Survival function and layer moments
#'
#' `survival(dist, q)` is `P(X > q)`, accurate far into the tail;
#' `layer_variance(dist, limit, attachment)` is the variance of the loss to
#' the layer `limit` xs `attachment` (`Inf` for an unlimited layer), and
#' `layer_second_moment(dist, limit, attachment)` its second moment
#' `E[Y^2]`, in closed form where the family has one, so
#' `layer_variance = layer_second_moment - layer^2`.
#' Defined for [lognormal], the Pareto-family severities ([pareto], [piecewise_pareto],
#' [log_affine_pareto], [generalized_pareto]) and for [gamma_distribution],
#' [tweedie], [weibull_distribution], [loglogistic_distribution],
#' [exponential_distribution],
#' [inverse_gamma_distribution], [inverse_gaussian_distribution],
#' [burr_distribution], [beta_distribution], [kumaraswamy_distribution],
#' [kappa_distribution],
#' [truncated_distribution], [affine_distribution], [size_of_loss],
#' [policy_limits_distribution], [mixture_distribution] and
#' [custom_distribution].
#'
#' @param dist A severity, one of those above.
#' @param q Numeric vector.
#' @param limit Layer limit, a single number.
#' @param attachment Layer attachment, a single number.
#' @param ... Unused; for methods.
#' @returns A numeric vector (`survival`) or a single number
#'   (`layer_variance`, `layer_second_moment`).
#' @name pareto_severity
#' @examples
#' p <- pareto(500, 2)
#' survival(p, c(1000, 2000))
#' layer_variance(p, 4000, 1000)
#' layer_second_moment(p, 4000, 1000)
#' d <- lognormal(7, 0.5)
#' survival(d, 3000)
#' layer_second_moment(d, 4000, 1000)
NULL

#' @rdname pareto_severity
#' @export
survival <- S7::new_generic("survival", "dist", function(dist, q, ...) S7::S7_dispatch())

#' @rdname pareto_severity
#' @export
layer_variance <- S7::new_generic("layer_variance", "dist", function(dist, limit, attachment, ...) {
  S7::S7_dispatch()
})

#' @rdname pareto_severity
#' @export
layer_second_moment <- S7::new_generic("layer_second_moment", "dist",
                                       function(dist, limit, attachment, ...) S7::S7_dispatch())

#' Single-parameter Pareto distribution
#'
#' `P(X > x) = (t / x)^alpha` for `x >= t`, optionally truncated (conditioned
#' on `X < truncation`). Parameters are read-only properties: `d@t`,
#' `d@alpha`, `d@truncation` (`Inf` if none).
#'
#' Supports [mean()], [variance()], [stats::quantile()], [cdf()],
#' [survival()], [draws()], [lev()], [stop_loss()], [layer()],
#' [layer_variance()] and [print()], and can be discretized with
#' [discretize()] or used in [simulate_events()].
#'
#' @param t Threshold; finite and positive.
#' @param alpha Pareto alpha; finite and positive.
#' @param truncation Truncation point above `t`, or `NULL` for none.
#' @returns A `pareto` object, which inherits from [distribution].
#' @seealso [pareto_fit()] to estimate `alpha` from large losses.
#' @param ptr Internal: an existing object to wrap.
#' @export
#' @examples
#' p <- pareto(500, 2)
#' layer(p, 4000, 1000)
#' mean(p)
#' pareto(500, 2, truncation = 8000)
pareto <- S7::new_class(
  "pareto",
  parent = distribution,
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("Pareto"),
    t = S7::new_property(S7::class_double, getter = function(self) self@ptr$t()),
    alpha = S7::new_property(S7::class_double, getter = function(self) self@ptr$alpha()),
    truncation = S7::new_property(S7::class_double, getter = function(self) self@ptr$truncation())
  ),
  constructor = function(t, alpha, truncation = NULL, ptr = NULL) {
    if (is.null(ptr)) {
      ptr <- rust_result(Pareto$new(as.double(t), as.double(alpha), truncation_arg(truncation)))
    }
    S7::new_object(S7::S7_object(), ptr = ptr)
  }
)

#' Maximum likelihood fits to large losses
#'
#' Estimate the alpha of a [pareto], the alphas of a [piecewise_pareto], or
#' the initial and tail alphas of Riegel's [generalized_pareto], from large
#' losses, each conditioned on exceeding its reporting threshold (raised to
#' the lowest threshold of the fit), with losses capped by a policy limit
#' treated as censored. Untruncated Pareto estimates are closed forms;
#' truncated ones are solved numerically and clamped to `[0.001, 1000]`. A
#' piecewise Pareto truncated as a whole (`truncation_type = "wd"`) couples
#' the alphas, which are then solved together. The generalized Pareto fit
#' is untruncated; read its alphas as `t / g@beta` and `1 / g@xi`.
#'
#' @param losses Numeric vector of losses at or above `t` (`t[1]`).
#' @param t Threshold (`pareto_fit`) or thresholds (`piecewise_pareto_fit`).
#' @param reporting_thresholds Per-loss reporting thresholds, or `NULL`.
#' @param censored Logical vector, `TRUE` where a loss was capped, or `NULL`.
#' @param weights Per-loss weights, or `NULL`.
#' @param truncation Truncation point, or `NULL`.
#' @param truncation_type For `piecewise_pareto_fit()`: `"lp"` to truncate
#'   the last piece, `"wd"` the whole distribution.
#' @returns A [pareto], [piecewise_pareto] or [generalized_pareto] object.
#' @export
#' @examples
#' pareto_fit(c(1500, 2500, 4000, 10000), 1000, censored = c(FALSE, FALSE, FALSE, TRUE))
#' piecewise_pareto_fit(c(1200, 1500, 2500, 6000), c(1000, 2000))
#' g <- generalized_pareto_fit(c(1100, 1300, 1750, 2600, 4100, 9000, 25000), 1000)
#' c(alpha_ini = 1000 / g@beta, alpha_tail = 1 / g@xi)
pareto_fit <- function(losses, t, reporting_thresholds = NULL, censored = NULL,
                       weights = NULL, truncation = NULL) {
  ptr <- rust_result(Pareto$fit(
    as.double(losses), as.double(t), optional_arg(reporting_thresholds),
    optional_arg(censored), optional_arg(weights), truncation_arg(truncation)
  ))
  pareto(ptr = ptr)
}

#' @rdname pareto_fit
#' @export
piecewise_pareto_fit <- function(losses, t, reporting_thresholds = NULL, censored = NULL,
                                 weights = NULL, truncation = NULL, truncation_type = "lp") {
  ptr <- rust_result(PiecewisePareto$fit(
    as.double(losses), as.double(t), optional_arg(reporting_thresholds),
    optional_arg(censored), optional_arg(weights), truncation_arg(truncation),
    as.character(truncation_type)
  ))
  piecewise_pareto(ptr = ptr)
}

#' @rdname pareto_fit
#' @details `pareto_standard_error()` and `piecewise_pareto_standard_errors()`
#'   take the same arguments as the fits and give the standard error of each
#'   alpha from the observed information: `alpha / sqrt(n)` untruncated, `n`
#'   the uncensored weight (ending in the piece, for a piecewise Pareto,
#'   whose alphas are uncorrelated; `NaN` where none does). A truncated fit
#'   adds the conditioning terms; a piecewise Pareto truncated as a whole
#'   couples its alphas and is refused.
#' @export
pareto_standard_error <- function(losses, t, reporting_thresholds = NULL, censored = NULL,
                                  weights = NULL, truncation = NULL) {
  rust_result(pareto_fit_standard_error_rust(
    as.double(losses), as.double(t), optional_arg(reporting_thresholds),
    optional_arg(censored), optional_arg(weights), truncation_arg(truncation)
  ))
}

#' @rdname pareto_fit
#' @export
piecewise_pareto_standard_errors <- function(losses, t, reporting_thresholds = NULL,
                                             censored = NULL, weights = NULL,
                                             truncation = NULL, truncation_type = "lp") {
  rust_result(piecewise_pareto_fit_standard_errors_rust(
    as.double(losses), as.double(t), optional_arg(reporting_thresholds),
    optional_arg(censored), optional_arg(weights), truncation_arg(truncation),
    as.character(truncation_type)
  ))
}

#' @rdname pareto_fit
#' @export
generalized_pareto_fit <- function(losses, t, reporting_thresholds = NULL, censored = NULL,
                                   weights = NULL) {
  ptr <- rust_result(GeneralizedPareto$fit_riegel(
    as.double(losses), as.double(t), optional_arg(reporting_thresholds),
    optional_arg(censored), optional_arg(weights)
  ))
  generalized_pareto(ptr = ptr)
}

#' Convert a local Pareto distribution to piecewise Pareto
#'
#' The local Pareto distribution with local alpha `alpha(x)` above `t`
#' (and `P(X > x) = 1` below it), approximated by a [piecewise_pareto]
#' that matches its survival function exactly at the thresholds and within
#' `rel_tolerance` between them. The conversion stops at `stop_at` or where
#' the survival function falls below `stop_survival`; the local alpha there
#' continues as the tail.
#'
#' @param t Threshold; finite and positive.
#' @param alpha A function of one amount returning the local alpha there:
#'   finite and non-negative, positive where the conversion stops.
#' @param rel_tolerance Largest relative error in the survival function.
#' @param stop_survival,stop_at Where to stop.
#' @returns A list: `severity` (a [piecewise_pareto]), `max_relative_error`
#'   and `approximated_to`.
#' @export
#' @examples
#' res <- local_pareto_to_piecewise(1000, function(x) 1.5 + 0.3 * log(x / 1000))
#' res$max_relative_error
#' res$severity
local_pareto_to_piecewise <- function(t, alpha, rel_tolerance = 1e-4, stop_survival = 1e-9,
                                      stop_at = Inf) {
  res <- rust_result(local_pareto_convert(
    as.double(t), function(x) as.double(alpha(x)), as.double(rel_tolerance),
    as.double(stop_survival), as.double(stop_at)
  ))
  list(severity = piecewise_pareto(ptr = res$severity),
       max_relative_error = res$max_relative_error,
       approximated_to = res$approximated_to)
}

#' Piecewise Pareto distribution
#'
#' Alpha `alpha[k]` above threshold `t[k]`: the general large-loss model and
#' the result of tower matching. Properties: `d@t`, `d@alpha`,
#' `d@truncation` (`Inf` if none), `d@truncation_type`.
#'
#' Supports the same operations as [pareto].
#'
#' @param t Strictly increasing positive thresholds.
#' @param alpha One alpha per threshold; interior ones may be 0, the last
#'   must be positive.
#' @param truncation Truncation point above the last threshold, or `NULL`.
#' @param truncation_type `"lp"` to truncate the last piece only, `"wd"` to
#'   truncate the whole distribution.
#' @returns A `piecewise_pareto` object, which inherits from [distribution].
#' @param ptr Internal: an existing object to wrap.
#' @export
#' @examples
#' pp <- piecewise_pareto(c(1000, 2000), c(1, 2))
#' survival(pp, 4000)
#' stop_loss(pp, 2000)
piecewise_pareto <- S7::new_class(
  "piecewise_pareto",
  parent = distribution,
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("PiecewisePareto"),
    t = S7::new_property(S7::class_double, getter = function(self) self@ptr$t()),
    alpha = S7::new_property(S7::class_double, getter = function(self) self@ptr$alpha()),
    truncation = S7::new_property(S7::class_double, getter = function(self) self@ptr$truncation()),
    truncation_type = S7::new_property(
      S7::class_character, getter = function(self) self@ptr$truncation_type()
    )
  ),
  constructor = function(t, alpha, truncation = NULL, truncation_type = "lp", ptr = NULL) {
    if (is.null(ptr)) {
      ptr <- rust_result(PiecewisePareto$new(
        as.double(t), as.double(alpha), truncation_arg(truncation), as.character(truncation_type)
      ))
    }
    S7::new_object(S7::S7_object(), ptr = ptr)
  }
)

#' Log-affine local Pareto distribution
#'
#' The local Pareto alpha `alpha0 * (1 + gamma * log(x / t))` rises linearly
#' in the log of the amount, so with `L = log(x / t)`,
#' `P(X > x) = exp(-alpha0 L - alpha0 gamma L^2 / 2)`. Give either `gamma`
#' or `delta = alpha0 * gamma * log(2)`, the rise in alpha each time the
#' amount doubles. Properties: `d@t`, `d@alpha0`, `d@gamma`, `d@delta`.
#'
#' Supports the same operations as [pareto], and [local_alpha()].
#'
#' @param t Threshold; finite and positive.
#' @param alpha0 Local alpha at `t`; finite and positive.
#' @param gamma Non-negative; 0 gives the Pareto.
#' @param delta Alternative to `gamma`.
#' @param ptr Internal: an existing object to wrap.
#' @returns A `log_affine_pareto` object, which inherits from [distribution].
#' @export
#' @examples
#' d <- log_affine_pareto(1e6, 1.5, delta = 0.5)
#' local_alpha(d, 2e6)
#' layer(d, 4e6, 1e6)
log_affine_pareto <- S7::new_class(
  "log_affine_pareto",
  parent = distribution,
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("LogAffinePareto"),
    t = S7::new_property(S7::class_double, getter = function(self) self@ptr$t()),
    alpha0 = S7::new_property(S7::class_double, getter = function(self) self@ptr$alpha0()),
    gamma = S7::new_property(S7::class_double, getter = function(self) self@ptr$gamma()),
    delta = S7::new_property(S7::class_double, getter = function(self) self@ptr$delta())
  ),
  constructor = function(t, alpha0, gamma = NULL, delta = NULL, ptr = NULL) {
    if (!is.null(ptr)) return(S7::new_object(S7::S7_object(), ptr = ptr))
    if (is.null(gamma) == is.null(delta)) {
      stop("give exactly one of gamma and delta")
    }
    ptr <- if (is.null(delta)) {
      rust_result(LogAffinePareto$new(as.double(t), as.double(alpha0), as.double(gamma)))
    } else {
      rust_result(LogAffinePareto$from_delta(as.double(t), as.double(alpha0), as.double(delta)))
    }
    S7::new_object(S7::S7_object(), ptr = ptr)
  }
)

#' Local Pareto alpha
#'
#' The elasticity `-x S'(x) / S(x)` of the survival function at `x`.
#'
#' @param dist A [log_affine_pareto].
#' @param x Numeric vector.
#' @param ... Unused; for methods.
#' @returns Numeric vector the length of `x`.
#' @export
#' @examples
#' local_alpha(log_affine_pareto(1000, 2, gamma = 0.5), c(1000, 2000))
local_alpha <- S7::new_generic("local_alpha", "dist", function(dist, x, ...) S7::S7_dispatch())

S7::method(local_alpha, log_affine_pareto) <- function(dist, x, ...) {
  dist@ptr$local_alpha(as.double(x))
}

#' Generalized Pareto severity
#'
#' `P(X > x) = (1 + xi (x - location) / beta)^(-1 / xi)` above `location`.
#' `generalized_pareto_riegel(t, alpha_ini, alpha_tail)` is Riegel's
#' parameterization: local alpha `alpha_ini` at the threshold `t`, tending
#' to `alpha_tail` far out. Properties: `d@xi`, `d@beta`, `d@location`. For
#' tail estimation from draws, see [gpd_fit()].
#'
#' Supports the same operations as [pareto].
#'
#' @param xi Shape.
#' @param beta Scale; finite and positive.
#' @param location Start of the support.
#' @returns A `generalized_pareto` object, which inherits from
#'   [distribution].
#' @param ptr Internal: an existing object to wrap.
#' @export
#' @examples
#' g <- generalized_pareto_riegel(1000, 2, 1.5)
#' survival(g, 2000)
#' layer(g, 4000, 1000)
generalized_pareto <- S7::new_class(
  "generalized_pareto",
  parent = distribution,
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("GeneralizedPareto"),
    xi = S7::new_property(S7::class_double, getter = function(self) self@ptr$xi()),
    beta = S7::new_property(S7::class_double, getter = function(self) self@ptr$beta()),
    location = S7::new_property(S7::class_double, getter = function(self) self@ptr$location())
  ),
  constructor = function(xi, beta, location = 0, ptr = NULL) {
    if (is.null(ptr)) {
      ptr <- rust_result(GeneralizedPareto$new(as.double(xi), as.double(beta), as.double(location)))
    }
    S7::new_object(S7::S7_object(), ptr = ptr)
  }
)

#' @rdname generalized_pareto
#' @param t Threshold; finite and positive.
#' @param alpha_ini Local alpha at `t`; positive.
#' @param alpha_tail Local alpha far out; positive.
#' @export
generalized_pareto_riegel <- function(t, alpha_ini, alpha_tail) {
  ptr <- rust_result(GeneralizedPareto$riegel(as.double(t), as.double(alpha_ini), as.double(alpha_tail)))
  generalized_pareto(ptr = ptr)
}

#' Gamma distribution
#'
#' Shape `shape` and scale `scale`: mean `shape * scale`, variance
#' `shape * scale^2`, as in [stats::dgamma()]. `gamma_from_mean_cv()` takes
#' the mean and coefficient of variation; `gamma_from_mean_dispersion()` the
#' GLM parameterization, mean `mu` and dispersion `phi` (variance
#' `phi * mu^2`). Properties: `d@shape`, `d@scale`.
#'
#' Supports the same operations as [pareto], plus [log_density()].
#'
#' @param shape,scale Finite and positive.
#' @returns A `gamma_distribution` object, which inherits from [distribution].
#' @param ptr Internal: an existing object to wrap.
#' @export
#' @examples
#' g <- gamma_from_mean_cv(1000, 0.5)
#' g@shape
#' layer(g, 1000, 1000)
gamma_distribution <- S7::new_class(
  "gamma_distribution",
  parent = distribution,
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("GammaDist"),
    shape = S7::new_property(S7::class_double, getter = function(self) self@ptr$shape()),
    scale = S7::new_property(S7::class_double, getter = function(self) self@ptr$scale())
  ),
  constructor = function(shape, scale, ptr = NULL) {
    if (is.null(ptr)) ptr <- rust_result(GammaDist$new(as.double(shape), as.double(scale)))
    S7::new_object(S7::S7_object(), ptr = ptr)
  }
)

#' @rdname gamma_distribution
#' @param mean Mean; finite and positive.
#' @param cv Coefficient of variation; finite and positive.
#' @export
gamma_from_mean_cv <- function(mean, cv) {
  gamma_distribution(ptr = rust_result(GammaDist$from_mean_cv(as.double(mean), as.double(cv))))
}

#' @rdname gamma_distribution
#' @param dispersion GLM dispersion `phi`; finite and positive.
#' @export
gamma_from_mean_dispersion <- function(mean, dispersion) {
  gamma_distribution(ptr = rust_result(GammaDist$from_mean_dispersion(as.double(mean), as.double(dispersion))))
}

#' Tweedie distribution
#'
#' Mean `mean`, dispersion `dispersion` and power `1 < power < 2`: variance
#' `dispersion * mean^power`, a point mass `exp(-lambda)` at 0 and a
#' continuous density above it. It is a Poisson number of gamma losses, the
#' GLM family for pure premium; `tweedie_from_poisson_gamma()` builds it
#' from those. `tweedie_from_cv()` takes the power, mean and coefficient of
#' variation, `tweedie_from_cv_dispersion()` the mean, coefficient of
#' variation and dispersion (the power then follows), and
#' `tweedie_from_compound()` a Poisson count's mean with a gamma severity's
#' mean and coefficient of variation, as `aggregate` 2.1.0's
#' `TweedieConversion`. Properties: `d@mean_param`, `d@dispersion`,
#' `d@power`, `d@lambda` (expected number of losses), `d@severity` (a
#' [gamma_distribution]), `d@cv`, `d@severity_mean`, `d@severity_cv` and
#' `d@p0` (`exp(-lambda)`, the probability of no loss).
#'
#' Supports the same operations as [pareto], plus [log_density()].
#'
#' @param mean Mean; finite and positive.
#' @param dispersion Finite and positive.
#' @param power In `(1, 2)`.
#' @returns A `tweedie` object, which inherits from [distribution].
#' @param ptr Internal: an existing object to wrap.
#' @export
#' @examples
#' y <- tweedie(500, 40, 1.6)
#' cdf(y, 0) - exp(-y@lambda)
#' log_density(y, c(100, 500))
#' tweedie_from_cv(1.5, 100, 0.5)@dispersion # 2.5
#' tweedie_from_compound(10, 10, 1) # power 1.5, dispersion 2
tweedie <- S7::new_class(
  "tweedie",
  parent = distribution,
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("TweedieDist"),
    mean_param = S7::new_property(S7::class_double, getter = function(self) self@ptr$mean()),
    dispersion = S7::new_property(S7::class_double, getter = function(self) self@ptr$dispersion()),
    power = S7::new_property(S7::class_double, getter = function(self) self@ptr$power()),
    lambda = S7::new_property(S7::class_double, getter = function(self) self@ptr$lambda()),
    severity = S7::new_property(S7::class_any, getter = function(self) {
      gamma_distribution(ptr = self@ptr$severity())
    }),
    cv = S7::new_property(S7::class_double, getter = function(self) self@ptr$cv()),
    severity_mean = S7::new_property(S7::class_double, getter = function(self) self@ptr$severity_mean()),
    severity_cv = S7::new_property(S7::class_double, getter = function(self) self@ptr$severity_cv()),
    p0 = S7::new_property(S7::class_double, getter = function(self) self@ptr$p0())
  ),
  constructor = function(mean, dispersion, power, ptr = NULL) {
    if (is.null(ptr)) {
      ptr <- rust_result(TweedieDist$new(as.double(mean), as.double(dispersion), as.double(power)))
    }
    S7::new_object(S7::S7_object(), ptr = ptr)
  }
)

#' @rdname tweedie
#' @param lambda Expected number of losses; finite and positive.
#' @param shape,scale Gamma shape and scale of each loss.
#' @export
tweedie_from_poisson_gamma <- function(lambda, shape, scale) {
  tweedie(ptr = rust_result(TweedieDist$from_poisson_gamma(as.double(lambda), as.double(shape), as.double(scale))))
}

#' @rdname tweedie
#' @param cv The Tweedie's coefficient of variation (not the severity's).
#' @export
tweedie_from_cv <- function(power, mean, cv) {
  tweedie(ptr = rust_result(TweedieDist$from_cv(as.double(power), as.double(mean), as.double(cv))))
}

#' @rdname tweedie
#' @export
tweedie_from_cv_dispersion <- function(mean, cv, dispersion) {
  tweedie(ptr = rust_result(TweedieDist$from_cv_dispersion(
    as.double(mean), as.double(cv), as.double(dispersion)
  )))
}

#' @rdname tweedie
#' @param frequency Expected number of losses of a Poisson count.
#' @param severity_mean,severity_cv The gamma severity's mean and
#'   coefficient of variation.
#' @export
tweedie_from_compound <- function(frequency, severity_mean, severity_cv) {
  tweedie(ptr = rust_result(TweedieDist$from_compound(
    as.double(frequency), as.double(severity_mean), as.double(severity_cv)
  )))
}

#' Weibull distribution
#'
#' `P(X > x) = exp(-(x / scale)^shape)`, as [stats::dweibull()]. Heavier
#' than exponential below shape 1. Properties: `d@shape`, `d@scale`.
#'
#' Supports the same operations as [pareto].
#'
#' @param shape,scale Finite and positive.
#' @param ptr Internal: an existing object to wrap.
#' @returns A `weibull_distribution` object, which inherits from
#'   [distribution].
#' @export
#' @examples
#' w <- weibull_distribution(0.7, 1000)
#' stop_loss(w, 5000)
weibull_distribution <- S7::new_class(
  "weibull_distribution",
  parent = distribution,
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("WeibullDist"),
    shape = S7::new_property(S7::class_double, getter = function(self) self@ptr$shape()),
    scale = S7::new_property(S7::class_double, getter = function(self) self@ptr$scale())
  ),
  constructor = function(shape, scale, ptr = NULL) {
    if (is.null(ptr)) ptr <- rust_result(WeibullDist$new(as.double(shape), as.double(scale)))
    S7::new_object(S7::S7_object(), ptr = ptr)
  }
)

#' Loglogistic distribution
#'
#' `F(x) = (x / scale)^shape / (1 + (x / scale)^shape)`, as actuar's
#' `dllogis()` and SciPy's `fisk`; `scale` is the median. Its [cdf()] is
#' Clark's loglogistic growth curve. The mean is infinite for `shape <= 1`
#' and the variance for `shape <= 2`; limited and layer moments always
#' exist. Properties: `d@shape`, `d@scale`.
#'
#' Supports the same operations as [pareto].
#'
#' @param shape,scale Finite and positive.
#' @param ptr Internal: an existing object to wrap.
#' @returns A `loglogistic_distribution` object, which inherits from
#'   [distribution].
#' @export
#' @examples
#' g <- loglogistic_distribution(1.5, 24)
#' cdf(g, c(12, 24, 48)) # share of ultimate reported by age
#' lev(g, 120)
loglogistic_distribution <- S7::new_class(
  "loglogistic_distribution",
  parent = distribution,
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("LoglogisticDist"),
    shape = S7::new_property(S7::class_double, getter = function(self) self@ptr$shape()),
    scale = S7::new_property(S7::class_double, getter = function(self) self@ptr$scale())
  ),
  constructor = function(shape, scale, ptr = NULL) {
    if (is.null(ptr)) ptr <- rust_result(LoglogisticDist$new(as.double(shape), as.double(scale)))
    S7::new_object(S7::S7_object(), ptr = ptr)
  }
)

#' Exponential distribution
#'
#' `S(x) = exp(-x / scale)`, as R's `dexp(rate = 1 / scale)` and SciPy's
#' `expon`; `scale` is the mean. Memoryless, so every layer moment is in
#' closed form. Property: `d@scale`.
#'
#' Supports the same operations as [pareto].
#'
#' @param mean Finite and positive: the mean, the distribution's scale.
#' @param ptr Internal: an existing object to wrap.
#' @returns An `exponential_distribution` object, which inherits from
#'   [distribution].
#' @export
#' @examples
#' d <- exponential_distribution(2)
#' survival(d, 3)
#' layer(d, 1, 3) # memoryless: survival(d, 3) * lev(d, 1)
exponential_distribution <- S7::new_class(
  "exponential_distribution",
  parent = distribution,
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("ExponentialDist"),
    scale = S7::new_property(S7::class_double, getter = function(self) self@ptr$scale())
  ),
  constructor = function(mean, ptr = NULL) {
    if (is.null(ptr)) ptr <- rust_result(ExponentialDist$new(as.double(mean)))
    S7::new_object(S7::S7_object(), ptr = ptr)
  }
)

#' Inverse gamma distribution
#'
#' `X = scale / G` for `G` a unit-scale gamma with shape `shape`, as
#' actuar's `dinvgamma()` and SciPy's `invgamma`. The tail is Pareto-like:
#' the mean is infinite for `shape <= 1` and the variance for `shape <= 2`;
#' limited and layer moments always exist. Properties: `d@shape`,
#' `d@scale`.
#'
#' Supports the same operations as [pareto].
#'
#' @param shape,scale Finite and positive.
#' @param ptr Internal: an existing object to wrap.
#' @returns An `inverse_gamma_distribution` object, which inherits from
#'   [distribution].
#' @export
#' @examples
#' d <- inverse_gamma_distribution(3, 2000)
#' mean(d)
#' layer(d, 4000, 1000)
inverse_gamma_distribution <- S7::new_class(
  "inverse_gamma_distribution",
  parent = distribution,
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("InverseGammaDist"),
    shape = S7::new_property(S7::class_double, getter = function(self) self@ptr$shape()),
    scale = S7::new_property(S7::class_double, getter = function(self) self@ptr$scale())
  ),
  constructor = function(shape, scale, ptr = NULL) {
    if (is.null(ptr)) ptr <- rust_result(InverseGammaDist$new(as.double(shape), as.double(scale)))
    S7::new_object(S7::S7_object(), ptr = ptr)
  }
)

#' Inverse Gaussian distribution
#'
#' Mean `mean` and shape `shape` (lambda), variance `mean^3 / shape`, as
#' actuar's `dinvgauss()`. Properties: `d@mean_param`, `d@shape`.
#'
#' Supports the same operations as [pareto].
#'
#' @param mean,shape Finite and positive.
#' @param ptr Internal: an existing object to wrap.
#' @returns An `inverse_gaussian_distribution` object, which inherits from
#'   [distribution].
#' @export
#' @examples
#' d <- inverse_gaussian_distribution(1000, 4000)
#' sqrt(variance(d))
#' stop_loss(d, 2000)
inverse_gaussian_distribution <- S7::new_class(
  "inverse_gaussian_distribution",
  parent = distribution,
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("InverseGaussianDist"),
    mean_param = S7::new_property(S7::class_double, getter = function(self) self@ptr$mean_param()),
    shape = S7::new_property(S7::class_double, getter = function(self) self@ptr$shape())
  ),
  constructor = function(mean, shape, ptr = NULL) {
    if (is.null(ptr)) ptr <- rust_result(InverseGaussianDist$new(as.double(mean), as.double(shape)))
    S7::new_object(S7::S7_object(), ptr = ptr)
  }
)

#' Burr distribution
#'
#' The Burr (type XII): `P(X > x) = (1 + (x / scale)^gamma)^(-alpha)`, as
#' actuar's `dburr(shape1 = alpha, shape2 = gamma, scale)` and SciPy's
#' `burr12(c = gamma, d = alpha)`. With `alpha = 1` it is the
#' [loglogistic_distribution]; with `gamma = 1`, the Lomax. Moments exist
#' below `alpha * gamma`; limited and layer moments always do. Properties:
#' `d@alpha`, `d@gamma`, `d@scale`.
#'
#' Supports the same operations as [pareto].
#'
#' @param alpha,gamma,scale Finite and positive.
#' @param ptr Internal: an existing object to wrap.
#' @returns A `burr_distribution` object, which inherits from
#'   [distribution].
#' @export
#' @examples
#' d <- burr_distribution(1.5, 2, 1500)
#' survival(d, 3000)
#' layer(d, 1e5, 1e4)
burr_distribution <- S7::new_class(
  "burr_distribution",
  parent = distribution,
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("BurrDist"),
    alpha = S7::new_property(S7::class_double, getter = function(self) self@ptr$alpha()),
    gamma = S7::new_property(S7::class_double, getter = function(self) self@ptr$gamma()),
    scale = S7::new_property(S7::class_double, getter = function(self) self@ptr$scale())
  ),
  constructor = function(alpha, gamma, scale, ptr = NULL) {
    if (is.null(ptr)) {
      ptr <- rust_result(BurrDist$new(as.double(alpha), as.double(gamma), as.double(scale)))
    }
    S7::new_object(S7::S7_object(), ptr = ptr)
  }
)

#' Beta distribution on `[0, scale]`
#'
#' `X / scale` is Beta(`a`, `b`): a bounded severity, such as a damage
#' ratio times a sum insured. Properties: `d@a`, `d@b`, `d@scale`.
#'
#' Supports the same operations as [pareto].
#'
#' @param a,b,scale Finite and positive.
#' @param ptr Internal: an existing object to wrap.
#' @returns A `beta_distribution` object, which inherits from
#'   [distribution].
#' @export
#' @examples
#' d <- beta_distribution(2, 5, 10000)
#' mean(d)
#' lev(d, 3000)
beta_distribution <- S7::new_class(
  "beta_distribution",
  parent = distribution,
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("BetaDist"),
    a = S7::new_property(S7::class_double, getter = function(self) self@ptr$a()),
    b = S7::new_property(S7::class_double, getter = function(self) self@ptr$b()),
    scale = S7::new_property(S7::class_double, getter = function(self) self@ptr$scale())
  ),
  constructor = function(a, b, scale = 1, ptr = NULL) {
    if (is.null(ptr)) ptr <- rust_result(BetaDist$new(as.double(a), as.double(b), as.double(scale)))
    S7::new_object(S7::S7_object(), ptr = ptr)
  }
)

#' Kumaraswamy distribution on `[0, scale]`
#'
#' With `z = (x / scale)^a`, `P(X <= x) = 1 - (1 - z)^b`: a bounded
#' severity beside [beta_distribution], such as a damage ratio times a sum
#' insured, whose distribution function and quantile are closed, so it is
#' sampled by inverse transform. With `a = 1` it is the beta distribution
#' with shapes 1 and `b`; with `b = 1`, the power distribution
#' `P(X <= x) = (x / scale)^a`, the beta distribution with shapes `a`
#' and 1. Properties: `d@a`, `d@b`, `d@scale`.
#'
#' Supports the same operations as [pareto].
#'
#' @param a,b,scale Finite and positive.
#' @param ptr Internal: an existing object to wrap.
#' @returns A `kumaraswamy_distribution` object, which inherits from
#'   [distribution].
#' @export
#' @examples
#' d <- kumaraswamy_distribution(2, 3, 10000)
#' cdf(d, 5000)
#' quantile(d, 0.578125)
#' mean(d)
#' lev(d, 3000)
kumaraswamy_distribution <- S7::new_class(
  "kumaraswamy_distribution",
  parent = distribution,
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("KumaraswamyDist"),
    a = S7::new_property(S7::class_double, getter = function(self) self@ptr$a()),
    b = S7::new_property(S7::class_double, getter = function(self) self@ptr$b()),
    scale = S7::new_property(S7::class_double, getter = function(self) self@ptr$scale())
  ),
  constructor = function(a, b, scale = 1, ptr = NULL) {
    if (is.null(ptr)) {
      ptr <- rust_result(KumaraswamyDist$new(as.double(a), as.double(b), as.double(scale)))
    }
    S7::new_object(S7::S7_object(), ptr = ptr)
  }
)

#' Hosking's four-parameter kappa distribution
#'
#' With `z = (x - xi) / alpha`,
#' `P(X <= x) = (1 - h (1 - k z)^(1/k))^(1/h)`, where `(1 - k z)^(1/k)` is
#' `exp(-z)` at `k = 0` and `(1 - h w)^(1/h)` is `exp(-w)` at `h = 0`
#' (Hosking 1994). With `h = 1` it is the generalised Pareto distribution
#' (the exponential at `k = 0`), with `h = 0` the generalised extreme value
#' distribution (the Gumbel at `k = 0`) and with `h = -1` the generalised
#' logistic (the logistic at `k = 0`). `k` has the sign opposite to the
#' shape of [generalized_pareto]: a negative `k` is a heavy upper tail, with
#' moments of order `-1 / k` and above infinite, and a positive `k` a
#' support bounded above at `xi + alpha / k`. Mielke's kappa distribution is
#' the case `h < 0`, `k < 0` with a lower end at zero. Properties: `d@xi`,
#' `d@alpha`, `d@k`, `d@h`, and the ends of the support, `d@lower_bound`
#' and `d@upper_bound`.
#'
#' The distribution function and the quantile are closed, so it is sampled
#' by inverse transform. Where the lower end of the support is finite
#' (`h > 0`, or `k < 0`) and neither shape is above 1 it supports the same
#' operations as [pareto], its limited expected values and layers by
#' quadrature of the survival function; if that end is negative, `lev()`
#' and `stop_loss()` are of the loss as it is, a layer attaches at zero or
#' above, and what needs a loss from zero up refuses it. With `h <= 0` and
#' `k >= 0` the support has no lower end, and with a shape above 1 the
#' quadrature loses its accuracy at an end of the support: the
#' distribution then has its moments, distribution function, quantiles and
#' draws, `lev()`, `stop_loss()` and the layer functions return `NaN`, and
#' it is refused wherever a severity is asked for.
#'
#' The tests cover shapes that are zero or between `1e-300` and 50 in size,
#' a scale between `1e-300` and `1e300` and a location up to `1e300` in
#' size; outside that range every function returns `NaN`. The mean is
#' `-Inf` where the lower tail is too heavy (`h < 0` and `k >= -1 / h`).
#' `lev()`, `stop_loss()`, `TVaR()` and the layer functions also return
#' `NaN` where their quadrature does not give the value to the accuracy the
#' tests show: where a limit, a retention or an attachment less `xi`,
#' divided by `alpha`, leaves the floats' range (a limit of `1e10` under a
#' scale of `1e-300`); for a limit at which the survival function has
#' underflowed under a tail too heavy for the moment (`j * k < -0.9` for
#' the moment of order `j`, and a `k` nearer zero for a layer that attaches
#' far up the tail); and for a moment without a limit (`stop_loss()`,
#' `TVaR()`, a layer with an infinite limit) whose order is close to the
#' last that exists (`j * k < -0.952`: `stop_loss()` and `TVaR()` for `k`
#' between -1 and -0.952) or whose retention lies so far up the tail that
#' the survival function is below `1e-260` there, where the result is 0 if
#' the value is below the smallest float and `NaN` otherwise.
#'
#' @param xi Location, finite.
#' @param alpha Scale, finite and positive.
#' @param k,h Shapes, finite.
#' @param ptr Internal: an existing object to wrap.
#' @returns A `kappa_distribution` object, which inherits from
#'   [distribution].
#' @references Hosking, J. R. M. (1994). The four-parameter kappa
#'   distribution. IBM Journal of Research and Development 38(3), 251-258.
#' @export
#' @examples
#' # h = 1 and k = 0: the exponential distribution from 2 with mean 3.
#' d <- kappa_distribution(2, 3, 0, 1)
#' cdf(d, 5)
#' mean(d)
#' d@lower_bound
#' # h = 0 and k = 0: the Gumbel distribution, on the whole line.
#' g <- kappa_distribution(0, 1, 0, 0)
#' quantile(g, 0.5)
#' g@lower_bound
kappa_distribution <- S7::new_class(
  "kappa_distribution",
  parent = distribution,
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("KappaDist"),
    xi = S7::new_property(S7::class_double, getter = function(self) self@ptr$xi()),
    alpha = S7::new_property(S7::class_double, getter = function(self) self@ptr$alpha()),
    k = S7::new_property(S7::class_double, getter = function(self) self@ptr$k()),
    h = S7::new_property(S7::class_double, getter = function(self) self@ptr$h()),
    lower_bound = S7::new_property(S7::class_double, getter = function(self) self@ptr$lower_bound()),
    upper_bound = S7::new_property(S7::class_double, getter = function(self) self@ptr$upper_bound())
  ),
  constructor = function(xi, alpha, k, h, ptr = NULL) {
    if (is.null(ptr)) {
      ptr <- rust_result(KappaDist$new(as.double(xi), as.double(alpha), as.double(k), as.double(h)))
    }
    S7::new_object(S7::S7_object(), ptr = ptr)
  }
)

#' Truncated severity and splicing
#'
#' `truncated_distribution()` conditions a severity on
#' `lower < X <= upper`, as `aggregate`'s `sev_lb` and `sev_ub`: its
#' distribution function is `(F(x) - F(lower)) / (F(upper) - F(lower))` on
#' the window. Layer moments are exact, from the inner severity's.
#' Properties: `d@lower`, `d@upper`, `d@probability` (of the window under
#' the inner severity), `d@family` (the inner severity's).
#'
#' `splice_distribution()` is a [mixture_distribution] of such pieces:
#' component `i` conditioned on `(breaks[i], breaks[i + 1]]` with weight
#' `weights[i]`, such as a lognormal body and a Pareto tail.
#'
#' Supports the same operations as [pareto].
#'
#' @param severity Any severity but a [sampled] distribution.
#' @param lower,upper The window, `0 <= lower < upper <= Inf`.
#' @param weights Positive weights summing to 1.
#' @param components A list of severities, one per piece.
#' @param breaks One more than the components: 0, the joins, and the top
#'   (which may be `Inf`).
#' @param ptr Internal: an existing object to wrap.
#' @returns A `truncated_distribution` or a [mixture_distribution], which
#'   inherit from [distribution].
#' @export
#' @examples
#' t <- truncated_distribution(lognormal_from_mean_cv(1000, 1), upper = 5000)
#' cdf(t, 5000)
#' s <- splice_distribution(c(0.9, 0.1),
#'   list(lognormal_from_mean_cv(50, 1), pareto(100, 1.8)), c(0, 100, Inf))
#' cdf(s, 100)
truncated_distribution <- S7::new_class(
  "truncated_distribution",
  parent = distribution,
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("TruncatedDist"),
    lower = S7::new_property(S7::class_double, getter = function(self) self@ptr$lower()),
    upper = S7::new_property(S7::class_double, getter = function(self) self@ptr$upper()),
    probability = S7::new_property(S7::class_double, getter = function(self) self@ptr$probability()),
    family = S7::new_property(S7::class_character, getter = function(self) self@ptr$family())
  ),
  constructor = function(severity, lower = 0, upper = Inf, ptr = NULL) {
    if (is.null(ptr)) {
      ptr <- rust_result(TruncatedDist$new(severity@ptr, as.double(lower), as.double(upper)))
    }
    S7::new_object(S7::S7_object(), ptr = ptr)
  }
)

#' Scaled and shifted severity
#'
#' `affine_distribution()` is the loss `scale * X + shift` for a severity
#' `X`, as `aggregate`'s `10 * lognorm 1 + 20`: its distribution function is
#' `F((x - shift) / scale)`, and every layer moment is exact, from the inner
#' severity's. Properties: `d@scale`, `d@shift`, `d@family` (the inner
#' severity's).
#'
#' A negative `shift` puts the origin of the severity below zero (a
#' lognormal or a gamma with three parameters), so the loss can be negative.
#' Its moments, distribution function, quantiles and draws are those of the
#' loss as it is, and so are `lev()` and `stop_loss()` at any argument:
#' `lev(d, l)` is `l` below the support, and `lev(d, l) + stop_loss(d, l)`
#' is the mean. A layer attaches at zero or above (a negative attachment is
#' read as zero), so the layer from zero pays the positive part of the loss.
#' What needs a loss from zero up refuses such a severity: [truncated_distribution()],
#' [policy_limits_distribution()], another `affine_distribution()` over it, a
#' discretisation onto a grid, an exposure curve, an increased limit factor.
#'
#' Supports the same operations as [pareto].
#'
#' @param severity Any severity but a [sampled] distribution, and one that
#'   cannot be negative.
#' @param scale Positive.
#' @param shift Finite, of either sign.
#' @param ptr Internal: an existing object to wrap.
#' @returns An `affine_distribution`, which inherits from [distribution].
#' @export
#' @examples
#' y <- affine_distribution(lognormal(0, 1), scale = 10, shift = 20)
#' mean(y)
#' cdf(y, 20)
#' # A lognormal whose origin is at -100.
#' z <- affine_distribution(lognormal(5, 0.5), shift = -100)
#' lev(z, -150)
#' lev(z, -50) + stop_loss(z, -50) - mean(z)
affine_distribution <- S7::new_class(
  "affine_distribution",
  parent = distribution,
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("AffineDist"),
    scale = S7::new_property(S7::class_double, getter = function(self) self@ptr$scale()),
    shift = S7::new_property(S7::class_double, getter = function(self) self@ptr$shift()),
    family = S7::new_property(S7::class_character, getter = function(self) self@ptr$family())
  ),
  constructor = function(severity, scale = 1, shift = 0, ptr = NULL) {
    if (is.null(ptr)) {
      ptr <- rust_result(AffineDist$new(severity@ptr, as.double(scale), as.double(shift)))
    }
    S7::new_object(S7::S7_object(), ptr = ptr)
  }
)

#' Severity from a size-of-loss table
#'
#' `size_of_loss()` reads a severity from claim counts and loss totals by
#' size band, as Werner and Modlin's *Basic Ratemaking* chapter 11 prices
#' increased limits and deductibles. Each band's claims sit at the band's
#' average, so the limited expected value is exact at every band edge,
#' `(losses below b + b * claims above b) / claims`, and [ilf()],
#' [loss_elimination_ratio()] and every layer function take it. The mean is
#' the table's; the variance sees only the band averages. Properties:
#' `d@bounds`, `d@counts`, `d@losses`, `d@claims`. [censored_las()] combines
#' tables censored at several policy limits.
#'
#' Supports the same operations as [pareto].
#'
#' @param bounds `length(counts) + 1` band bounds, from 0 or above, strictly
#'   increasing; the last may be `Inf`.
#' @param counts Claims in each band.
#' @param losses Their loss totals. Each band's average must lie within its
#'   bounds (a claim capped at a policy limit belongs to the band below the
#'   limit).
#' @param ptr Internal: an existing object to wrap.
#' @returns A `size_of_loss`, which inherits from [distribution].
#' @export
#' @examples
#' t <- size_of_loss(c(0, 100e3, 250e3, 500e3, 1e6), c(2324, 1923, 680, 73),
#'                   c(117629223, 307599929, 222793514, 43047470))
#' lev(t, 100e3)
#' ilf(t, 250e3, 100e3)
size_of_loss <- S7::new_class(
  "size_of_loss",
  parent = distribution,
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("SizeOfLossDist"),
    bounds = S7::new_property(S7::class_double, getter = function(self) self@ptr$bounds()),
    counts = S7::new_property(S7::class_double, getter = function(self) self@ptr$counts()),
    losses = S7::new_property(S7::class_double, getter = function(self) self@ptr$losses()),
    claims = S7::new_property(S7::class_double, getter = function(self) self@ptr$claims())
  ),
  constructor = function(bounds, counts, losses, ptr = NULL) {
    if (is.null(ptr)) {
      ptr <- rust_result(SizeOfLossDist$new(as.double(bounds), as.double(counts),
                                            as.double(losses)))
    }
    S7::new_object(S7::S7_object(), ptr = ptr)
  }
)


#' Severity under a mix of policy limits
#'
#' The loss `min(X, L)` where `L` is `limits[j]` with probability
#' `weights[j]`: a cedant's losses censored at its policies' limits. Every
#' layer moment is exact, from the base severity's, and the distribution
#' function has an atom at each finite limit, so it discretizes and
#' compounds like any severity. Properties: `d@limits`, `d@weights`
#' (normalized to sum to 1), `d@family` (the base severity's).
#'
#' Supports the same operations as [pareto].
#'
#' @param severity Any severity but a [sampled] distribution.
#' @param limits Positive policy limits; `Inf` for an unlimited policy.
#' @param weights Non-negative weights, one per limit, normalized to 1.
#' @param ptr Internal: an existing object to wrap.
#' @returns A `policy_limits_distribution`, which inherits from
#'   [distribution].
#' @export
#' @examples
#' d <- policy_limits_distribution(pareto(100, 2), c(1000, 5000), c(3, 1))
#' mean(d)
policy_limits_distribution <- S7::new_class(
  "policy_limits_distribution",
  parent = distribution,
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("PolicyLimitsDist"),
    limits = S7::new_property(S7::class_double, getter = function(self) self@ptr$limits()),
    weights = S7::new_property(S7::class_double, getter = function(self) self@ptr$weights()),
    family = S7::new_property(S7::class_character, getter = function(self) self@ptr$family())
  ),
  constructor = function(severity, limits, weights, ptr = NULL) {
    if (is.null(ptr)) {
      ptr <- rust_result(PolicyLimitsDist$new(severity@ptr, as.double(limits),
                                              as.double(weights)))
    }
    S7::new_object(S7::S7_object(), ptr = ptr)
  }
)

#' @rdname truncated_distribution
#' @export
splice_distribution <- function(weights, components, breaks) {
  ptr <- rust_result(MixtureDist$splice(
    as.double(weights), lapply(components, function(c) c@ptr), as.double(breaks)
  ))
  mixture_distribution(ptr = ptr)
}

#' Mixture of severities
#'
#' A loss from component `i` with probability `weights[i]`: attritional and
#' large losses in one severity. Distribution functions, limited expected
#' values and layer moments are the weighted sums of the components'.
#' Property: `d@weights`.
#'
#' Supports the same operations as [pareto], and can be discretized or used
#' in [simulate_events()].
#'
#' @param weights Positive weights summing to 1.
#' @param components A list of severities ([lognormal], [gamma_distribution],
#'   [weibull_distribution], Pareto-family, ...).
#' @param ptr Internal: an existing object to wrap.
#' @returns A `mixture_distribution` object, which inherits from
#'   [distribution].
#' @export
#' @examples
#' m <- mixture_distribution(c(0.9, 0.1), list(lognormal_from_mean_cv(1e4, 1), pareto(1e5, 2)))
#' mean(m)
mixture_distribution <- S7::new_class(
  "mixture_distribution",
  parent = distribution,
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("MixtureDist"),
    weights = S7::new_property(S7::class_double, getter = function(self) self@ptr$weights())
  ),
  constructor = function(weights, components, ptr = NULL) {
    if (is.null(ptr)) {
      ptr <- rust_result(MixtureDist$new(as.double(weights), lapply(components, function(c) c@ptr)))
    }
    S7::new_object(S7::S7_object(), ptr = ptr)
  }
)

#' Custom severity from your own distribution function
#'
#' The slow path for a distribution the package does not have: give its
#' `cdf`, and its `quantile` function if you have one (sampling inverts the
#' cdf by bisection otherwise, about a hundred cdf calls per draw). The
#' mean, variance, limited expected values and layer moments are computed
#' by Gauss-Legendre quadrature of the survival function between the
#' distribution's own quantiles, ignoring the probability above the
#' `1 - 1e-12` quantile. It goes anywhere a severity does (layers,
#' [compound_distribution()], [simulate_events()], copula marginals,
#' [mixture_distribution()]); calculations that meet one run
#' single-threaded on R's main thread, since every value calls back into R.
#'
#' Properties: `d@name`, `d@has_quantile`, `d@upper` (the `1 - 1e-12`
#' quantile, where the integrals stop) and `d@last_error` (the first error a
#' function raised after construction, or `""`; that value became `NaN`).
#'
#' Supports the same operations as [pareto].
#'
#' @param cdf `function(x)` returning `P(X <= x)` for one `x >= 0`: a number
#'   in `[0, 1]`, non-decreasing in `x`. Losses are non-negative.
#' @param quantile Optional `function(p)` returning the smallest `x` with
#'   `cdf(x) >= p`.
#' @param name Shown in errors and when printed.
#' @returns A `custom_distribution` object, which inherits from
#'   [distribution]. Construction fails if a function errors, returns a
#'   value out of range, or the cdf never reaches `1 - 1e-12`.
#' @export
#' @examples
#' d <- custom_distribution(function(x) 1 - exp(-x / 100), name = "exponential")
#' mean(d)
#' lev(d, 50)
custom_distribution <- S7::new_class(
  "custom_distribution",
  parent = distribution,
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("CustomDist"),
    name = S7::new_property(S7::class_character, getter = function(self) self@ptr$name()),
    has_quantile = S7::new_property(S7::class_logical, getter = function(self) self@ptr$has_quantile()),
    upper = S7::new_property(S7::class_double, getter = function(self) self@ptr$upper()),
    last_error = S7::new_property(S7::class_character, getter = function(self) self@ptr$last_error())
  ),
  constructor = function(cdf, quantile = NULL, name = "custom") {
    if (!is.function(cdf)) stop("cdf must be a function")
    if (!is.null(quantile) && !is.function(quantile)) stop("quantile must be a function or NULL")
    ptr <- rust_result(CustomDist$new(cdf, quantile, as.character(name)))
    S7::new_object(S7::S7_object(), ptr = ptr)
  }
)

#' Log density
#'
#' The log of the density at `x`. For a [tweedie], `x = 0` gives the log of
#' the point mass, `-lambda`.
#'
#' @param dist A [gamma_distribution] or [tweedie].
#' @param x Numeric vector.
#' @param ... Unused; for methods.
#' @returns Numeric vector the length of `x`.
#' @export
#' @examples
#' log_density(gamma_distribution(2, 3), c(1, 5))
log_density <- S7::new_generic("log_density", "dist", function(dist, x, ...) S7::S7_dispatch())

S7::method(log_density, gamma_distribution) <- function(dist, x, ...) dist@ptr$ln_pdf(as.double(x))
S7::method(log_density, tweedie) <- function(dist, x, ...) dist@ptr$ln_pdf(as.double(x))

for (cls in list(pareto, piecewise_pareto, log_affine_pareto, generalized_pareto,
                 gamma_distribution, tweedie, weibull_distribution, loglogistic_distribution,
                 exponential_distribution, inverse_gamma_distribution, inverse_gaussian_distribution, burr_distribution,
                 beta_distribution, kumaraswamy_distribution, kappa_distribution,
                 truncated_distribution,
                 affine_distribution, size_of_loss, policy_limits_distribution,
                 mixture_distribution, custom_distribution)) {
  S7::method(mean, cls) <- function(x, ...) x@ptr$mean()
  S7::method(variance, cls) <- function(dist, ...) dist@ptr$variance()
  S7::method(cdf, cls) <- function(dist, q, ...) dist@ptr$cdf(as.double(q))
  S7::method(survival, cls) <- function(dist, q, ...) dist@ptr$survival(as.double(q))
  S7::method(quantile, cls) <- function(x, probs, ...) {
    call <- sys.call()
    call[[1]] <- quote(quantile)
    rust_result(x@ptr$quantile(as.double(probs)), call)
  }
  S7::method(draws, cls) <- function(dist, n, seed, stream = 0, ...) {
    rust_result(dist@ptr$sample(as.double(n), as.double(seed), as.double(stream)), S7::S7_generic_call())
  }
  S7::method(lev, cls) <- function(dist, limit, ...) dist@ptr$lev(as.double(limit))
  S7::method(VaR, cls) <- function(dist, p, ...) rust_result(dist@ptr$quantile(as.double(p)), S7::S7_generic_call())
  S7::method(TVaR, cls) <- function(dist, p, ...) severity_tvar(dist@ptr, p, S7::S7_generic_call())
  S7::method(stop_loss, cls) <- function(dist, retention, ...) dist@ptr$stop_loss(as.double(retention))
  S7::method(layer, cls) <- function(dist, limit, attachment, ...) {
    dist@ptr$layer(as.double(limit), as.double(attachment))
  }
  S7::method(layer_variance, cls) <- function(dist, limit, attachment, ...) {
    dist@ptr$layer_variance(as.double(limit), as.double(attachment))
  }
  S7::method(layer_second_moment, cls) <- function(dist, limit, attachment, ...) {
    dist@ptr$layer_second_moment(as.double(limit), as.double(attachment))
  }
}

# The lognormal's other methods are in distributions.R, which is collated
# before these generics.
S7::method(survival, lognormal) <- function(dist, q, ...) dist@ptr$survival(as.double(q))
S7::method(layer_variance, lognormal) <- function(dist, limit, attachment, ...) {
  dist@ptr$layer_variance(as.double(limit), as.double(attachment))
}
S7::method(layer_second_moment, lognormal) <- function(dist, limit, attachment, ...) {
  dist@ptr$layer_second_moment(as.double(limit), as.double(attachment))
}

S7::method(print, pareto) <- function(x, ...) {
  tr <- if (is.finite(x@truncation)) sprintf(", truncation = %s", format(x@truncation, digits = 15)) else ""
  cat(sprintf("<pareto> t = %s, alpha = %s%s\n",
              format(x@t, digits = 15), format(x@alpha, digits = 15), tr))
  invisible(x)
}

S7::method(print, piecewise_pareto) <- function(x, ...) {
  cat(sprintf("<piecewise_pareto> %d pieces\n", length(x@t)))
  print(data.frame(t = x@t, alpha = x@alpha))
  if (is.finite(x@truncation)) {
    cat(sprintf("truncated at %s (%s)\n", format(x@truncation, digits = 15), x@truncation_type))
  }
  invisible(x)
}

S7::method(print, log_affine_pareto) <- function(x, ...) {
  cat(sprintf("<log_affine_pareto> t = %s, alpha0 = %s, gamma = %s (delta = %s)\n",
              format(x@t, digits = 15), format(x@alpha0, digits = 15),
              format(x@gamma, digits = 15), format(x@delta, digits = 15)))
  invisible(x)
}

S7::method(print, gamma_distribution) <- function(x, ...) {
  cat(sprintf("<gamma_distribution> shape = %s, scale = %s\n",
              format(x@shape, digits = 15), format(x@scale, digits = 15)))
  invisible(x)
}
S7::method(print, tweedie) <- function(x, ...) {
  cat(sprintf("<tweedie> mean = %s, dispersion = %s, power = %s\n",
              format(x@mean_param, digits = 15), format(x@dispersion, digits = 15),
              format(x@power, digits = 15)))
  invisible(x)
}
S7::method(print, weibull_distribution) <- function(x, ...) {
  cat(sprintf("<weibull_distribution> shape = %s, scale = %s\n",
              format(x@shape, digits = 15), format(x@scale, digits = 15)))
  invisible(x)
}
S7::method(print, loglogistic_distribution) <- function(x, ...) {
  cat(sprintf("<loglogistic_distribution> shape = %s, scale = %s\n",
              format(x@shape, digits = 15), format(x@scale, digits = 15)))
  invisible(x)
}
S7::method(print, exponential_distribution) <- function(x, ...) {
  cat(sprintf("<exponential_distribution> mean = %s\n", format(x@scale, digits = 15)))
  invisible(x)
}
S7::method(print, inverse_gamma_distribution) <- function(x, ...) {
  cat(sprintf("<inverse_gamma_distribution> shape = %s, scale = %s\n",
              format(x@shape, digits = 15), format(x@scale, digits = 15)))
  invisible(x)
}
S7::method(print, inverse_gaussian_distribution) <- function(x, ...) {
  cat(sprintf("<inverse_gaussian_distribution> mean = %s, shape = %s\n",
              format(x@mean_param, digits = 15), format(x@shape, digits = 15)))
  invisible(x)
}
S7::method(print, burr_distribution) <- function(x, ...) {
  cat(sprintf("<burr_distribution> alpha = %s, gamma = %s, scale = %s\n",
              format(x@alpha, digits = 15), format(x@gamma, digits = 15),
              format(x@scale, digits = 15)))
  invisible(x)
}
S7::method(print, beta_distribution) <- function(x, ...) {
  cat(sprintf("<beta_distribution> a = %s, b = %s, scale = %s\n",
              format(x@a, digits = 15), format(x@b, digits = 15), format(x@scale, digits = 15)))
  invisible(x)
}
S7::method(print, kumaraswamy_distribution) <- function(x, ...) {
  cat(sprintf("<kumaraswamy_distribution> a = %s, b = %s, scale = %s\n",
              format(x@a, digits = 15), format(x@b, digits = 15), format(x@scale, digits = 15)))
  invisible(x)
}
S7::method(print, kappa_distribution) <- function(x, ...) {
  cat(sprintf("<kappa_distribution> xi = %s, alpha = %s, k = %s, h = %s\n",
              format(x@xi, digits = 15), format(x@alpha, digits = 15),
              format(x@k, digits = 15), format(x@h, digits = 15)))
  invisible(x)
}
S7::method(print, truncated_distribution) <- function(x, ...) {
  cat(sprintf("<truncated_distribution> %s on (%s, %s]\n", x@family,
              format(x@lower, digits = 15), format(x@upper, digits = 15)))
  invisible(x)
}
S7::method(print, affine_distribution) <- function(x, ...) {
  cat(sprintf("<affine_distribution> %s * %s + %s\n", format(x@scale), x@family,
              format(x@shift)))
  invisible(x)
}
S7::method(print, size_of_loss) <- function(x, ...) {
  cat(sprintf("<size_of_loss> %d bands, %s claims, mean %s\n", length(x@counts),
              format(x@claims), format(mean(x), digits = 8)))
  invisible(x)
}
S7::method(print, policy_limits_distribution) <- function(x, ...) {
  cat(sprintf("<policy_limits_distribution> %s under limits %s\n", x@family,
              paste(format(x@limits, digits = 15), collapse = ", ")))
  invisible(x)
}
S7::method(print, custom_distribution) <- function(x, ...) {
  cat(sprintf("<custom_distribution> %s, mean = %s%s\n", x@name, format(mean(x), digits = 8),
              if (x@has_quantile) ", with quantile" else ""))
  invisible(x)
}

S7::method(print, mixture_distribution) <- function(x, ...) {
  cat(sprintf("<mixture_distribution> weights %s\n", paste(format(x@weights), collapse = ", ")))
  invisible(x)
}
S7::method(print, generalized_pareto) <- function(x, ...) {
  cat(sprintf("<generalized_pareto> xi = %s, beta = %s, location = %s\n",
              format(x@xi, digits = 15), format(x@beta, digits = 15),
              format(x@location, digits = 15)))
  invisible(x)
}

#' Binomial claim counts
#'
#' `n` risks, each claiming with probability `p`. Supports [pmf()],
#' [cdf()], [mean()], [variance()], `quantile()` and [draws()].
#'
#' @param n Number of trials, a non-negative whole number.
#' @param p Claim probability in `[0, 1)`.
#' @returns A `binomial_count` object, which inherits from [distribution].
#' @seealso [claim_count()] to choose a count by its dispersion.
#' @export
#' @examples
#' n <- binomial_count(10, 0.3)
#' pmf(n, 0:3)
#' mean(n)
binomial_count <- S7::new_class(
  "binomial_count",
  parent = distribution,
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("Binomial"),
    n = S7::new_property(S7::class_double, getter = function(self) self@ptr$n()),
    p = S7::new_property(S7::class_double, getter = function(self) self@ptr$p())
  ),
  constructor = function(n, p) {
    ptr <- rust_result(Binomial$new(as.double(n), as.double(p)))
    S7::new_object(S7::S7_object(), ptr = ptr)
  }
)

S7::method(pmf, binomial_count) <- function(dist, k, ...) rust_result(dist@ptr$pmf(as.double(k)), S7::S7_generic_call())
S7::method(cdf, binomial_count) <- function(dist, q, ...) rust_result(dist@ptr$cdf(as.double(q)), S7::S7_generic_call())
S7::method(mean, binomial_count) <- function(x, ...) x@ptr$mean()
S7::method(variance, binomial_count) <- function(dist, ...) dist@ptr$variance()
S7::method(quantile, binomial_count) <- function(x, probs, ...) {
  call <- sys.call()
  call[[1]] <- quote(quantile)
  rust_result(x@ptr$quantile(as.double(probs)), call)
}
S7::method(draws, binomial_count) <- function(dist, n, seed, stream = 0, ...) {
  rust_result(dist@ptr$sample(as.double(n), as.double(seed), as.double(stream)), S7::S7_generic_call())
}
S7::method(print, binomial_count) <- function(x, ...) {
  cat(sprintf("<binomial_count> n = %s, p = %s\n", format(x@n), format(x@p, digits = 15)))
  invisible(x)
}

#' Claim count by mean and dispersion
#'
#' The Panjer-class count with this mean and dispersion `Var[N] / E[N]`:
#' [binomial_count] below 1, [poisson_count] at 1, [negative_binomial_count]
#' above 1. A binomial needs a whole number of trials, so below 1 the trials
#' are `mean / (1 - dispersion)` rounded up: the mean is kept and the
#' dispersion moves up to the nearest attainable value.
#'
#' @param mean Mean number of claims; finite and non-negative.
#' @param dispersion Positive.
#' @returns A [binomial_count], [poisson_count] or [negative_binomial_count].
#' @export
#' @examples
#' claim_count(4, 2.5)
#' claim_count(10, 0.3)
claim_count <- function(mean, dispersion) {
  k <- rust_result(claim_count_parameters(as.double(mean), as.double(dispersion)))
  switch(k$kind,
    binomial = binomial_count(k$n, k$p),
    poisson = poisson_count(k$lambda),
    negative_binomial = negative_binomial_count(k$r, k$beta)
  )
}

#' Save and load distributions as JSON
#'
#' `dist_to_json()` writes a distribution as a versioned JSON document: its
#' family and the parameters its constructor takes, numbers bit for bit.
#' `dist_from_json()` reads it back as an equal distribution of the same
#' class. Mixtures are saved with their components. A [custom_distribution]
#' cannot be saved: it is an R function.
#'
#' @param dist Any distribution: a parametric severity, a
#'   [grid_distribution], a [sampled] distribution or a
#'   [mixture_distribution].
#' @param text A document written by `dist_to_json()`.
#' @returns `dist_to_json()`: a single string. `dist_from_json()`: the
#'   distribution.
#' @export
#' @examples
#' text <- dist_to_json(lognormal(7, 0.5))
#' d <- dist_from_json(text)
#' mean(d) == mean(lognormal(7, 0.5))
dist_to_json <- function(dist) rust_result(dist_to_json_rust(dist@ptr))

#' @rdname dist_to_json
#' @export
dist_from_json <- function(text) {
  r <- rust_result(dist_from_json_rust(as.character(text)))
  wrap_dist(r$family, r$ptr)
}

#' Save and load claim counts as JSON
#'
#' `count_to_json()` writes a claim count as a versioned JSON document: its
#' family and the parameters its constructor takes, numbers bit for bit. A
#' zero-modified or compound Poisson count holds the document of its inner
#' count. `count_from_json()` reads it back as an equal count.
#'
#' A document nests at most 127 levels of JSON, the depth the reader takes.
#' `count_to_json()` stops with an error for a longer chain: more than 127
#' zero-modified and compound Poisson counts, the outermost and the
#' innermost included, or more than 126 when the innermost is a mixed
#' Poisson or empirical count.
#'
#' @param count Any claim count: a [poisson_count], a
#'   [negative_binomial_count], a [binomial_count] or a [claim_count_dist].
#' @param text A document written by `count_to_json()`.
#' @returns `count_to_json()`: a single string. `count_from_json()`: the
#'   count, in the class a user would have built: a [poisson_count], a
#'   [negative_binomial_count] or a [binomial_count] for those three
#'   families (a `bernoulli_count()` reloads as a `binomial_count` with one
#'   trial and a `geometric_count()` as a `negative_binomial_count` with
#'   shape 1) and a [claim_count_dist] for every other. A document whose
#'   family is binomial with 2^53 trials or more is refused, since
#'   `binomial_count()` takes whole numbers below 2^53; the same binomial
#'   inside a zero-modified count loads.
#' @seealso [dist_to_json()] for a severity.
#' @export
#' @examples
#' n <- zero_truncated_count(poisson_count(2))
#' back <- count_from_json(count_to_json(n))
#' pmf(back, 3) == pmf(n, 3)
#' count_from_json(count_to_json(negative_binomial_count(2, 3)))
count_to_json <- function(count) rust_result(count_to_json_rust(count@ptr))

#' @rdname count_to_json
#' @export
count_from_json <- function(text) {
  r <- rust_result(count_from_json_rust(as.character(text)))
  switch(r$kind,
    poisson = poisson_count(r$ptr$lambda()),
    negative_binomial = negative_binomial_count(r$ptr$r(), r$ptr$beta()),
    binomial = binomial_count(r$ptr$n(), r$ptr$p()),
    claim_count_dist(r$ptr)
  )
}

# A Rust distribution pointer in the R class of its family.
wrap_dist <- function(family, ptr) {
  cls <- switch(family,
    lognormal = lognormal, pareto = pareto, piecewise_pareto = piecewise_pareto,
    log_affine_pareto = log_affine_pareto, generalized_pareto = generalized_pareto,
    gamma = gamma_distribution, tweedie = tweedie, weibull = weibull_distribution,
    loglogistic = loglogistic_distribution, exponential = exponential_distribution,
    inverse_gamma = inverse_gamma_distribution,
    inverse_gaussian = inverse_gaussian_distribution, burr = burr_distribution,
    beta = beta_distribution, kumaraswamy = kumaraswamy_distribution,
    kappa = kappa_distribution,
    truncated = truncated_distribution,
    affine = affine_distribution, size_of_loss = size_of_loss,
    policy_limits = policy_limits_distribution, mixture = mixture_distribution,
    grid = grid_distribution, sampled = sampled,
    stop("unknown family ", family)
  )
  cls(ptr = ptr)
}

#' Fit a severity to large losses
#'
#' Maximum likelihood fit of a severity to large losses, each conditioned on
#' exceeding its reporting threshold (left truncation), with losses capped
#' by a policy limit censored: the same data as [pareto_fit()]. The standard
#' errors and covariance come from the observed information. A Burr fit on
#' little data can drift towards a boundary where it mimics a Weibull or a
#' Pareto; check `converged` and the standard errors. The Lomax,
#' `S(x) = (1 + x / scale)^(-alpha)` (Bahnemann's Pareto), is fitted as a
#' Burr with `gamma = 1`, the loglogistic as the Burr with `alpha = 1`. With
#' `truncated_above`, each loss is also conditioned on not exceeding its
#' bound (the body families only).
#'
#' `"pareto"` and `"gen_pareto"` (Riegel's generalized Pareto, a
#' [generalized_pareto] at location `t` with `xi = 1 / alpha_tail` and
#' `beta = t / alpha_ini`) are fitted from the threshold `t` by their own
#' estimators and scored on the same likelihood, `t` among the parameters
#' but not counted in the AIC. They condition each loss on `max(r, t)` where
#' the body families condition on `r`: compare their AIC with a body
#' family's only when every reporting threshold is at least `t`.
#'
#' @param family `"lognormal"`, `"gamma"`, `"weibull"`, `"loglogistic"`,
#'   `"exponential"`, `"burr"`, `"lomax"`, `"pareto"` or `"gen_pareto"`.
#' @param truncated_above Per-loss bounds from above, or `NULL`: a loss is
#'   conditioned on not exceeding its bound (a study of claims up to 50,000);
#'   `Inf` means none.
#' @param t The threshold of `"pareto"` and `"gen_pareto"`, required for
#'   them; `NULL` for the others.
#' @inheritParams pareto_fit
#' @returns A list: `distribution` (the fitted severity), `parameters` and
#'   `standard_errors` (named), `covariance` (a matrix), `log_likelihood`,
#'   `aic`, `bic` and `converged`.
#' @export
#' @examples
#' y <- c(120, 300, 450, 800, 1500, 2600, 4000)
#' fit <- severity_fit("lognormal", y)
#' fit$parameters
#' severity_fit("weibull", y, reporting_thresholds = rep(100, 7))$aic
#' severity_fit("pareto", y, reporting_thresholds = rep(100, 7), t = 100)$aic
severity_fit <- function(family, losses, reporting_thresholds = NULL, censored = NULL,
                         weights = NULL, truncated_above = NULL, t = NULL) {
  r <- rust_result(severity_fit_rust(
    as.character(family), as.double(losses), optional_arg(reporting_thresholds),
    optional_arg(censored), optional_arg(weights), optional_arg(truncated_above),
    if (is.null(t)) NaN else as.double(t)
  ))
  list(
    distribution = wrap_dist(r$family, r$ptr), parameters = r$parameters,
    standard_errors = r$standard_errors,
    covariance = square_names(r$covariance, names(r$parameters)),
    log_likelihood = r$log_likelihood, aic = r$aic, bic = r$bic, converged = r$converged
  )
}

#' Product-limit estimate and goodness of fit for large losses
#'
#' `product_limit()` is the Kaplan-Meier estimator for left-truncated,
#' right-censored losses: at each value `x` where an uncensored loss lies,
#' the weight at risk (losses reported below `x` and not below it), the
#' uncensored weight there, and the survival conditional on the lowest
#' reporting threshold, `prod(1 - events / at_risk)`.
#'
#' `goodness_of_fit()` compares a severity with that estimate: P-P
#' (`survival` against `model_survival`, the model's survival conditional on
#' the lowest reporting threshold), Q-Q (`x` against `model_quantile`, the
#' model's conditional quantile at the middle of each step) and
#' `max_distance`, the largest gap between the two survival functions. With
#' a bound from above common to every loss (`truncated_above`), both sides
#' are conditioned on it too; bounds that differ are refused.
#'
#' `ks_p_value` is the classical two-sided Kolmogorov-Smirnov p-value of
#' `max_distance` among the losses (SciPy's `kstwo`; with one threshold and
#' no censoring, `ks.test()`'s exact p-value). It is optimistic for a fitted
#' severity: the parameters were chosen to bring the curve close to these
#' losses, so the true p-value is smaller. `tail_mean` and `tail_cv` are the
#' mean and coefficient of variation of `X | X > t`, `t` the lowest
#' reporting threshold, `Inf` where the moment diverges.
#'
#' @param severity A fitted or any other severity.
#' @inheritParams severity_fit
#' @inheritParams pareto_fit
#' @returns `product_limit()`: a data frame with `x`, `at_risk`, `events`,
#'   `survival`. `goodness_of_fit()`: a list with a data frame `table` (`x`,
#'   `at_risk`, `survival`, `model_survival`, `model_quantile`),
#'   `max_distance`, `ks_p_value`, `tail_mean` and `tail_cv`.
#' @export
#' @examples
#' product_limit(c(100, 200, 300, 400))
#' y <- c(120, 300, 450, 800, 1500, 2600)
#' goodness_of_fit(severity_fit("lognormal", y)$distribution, y)$max_distance
product_limit <- function(losses, reporting_thresholds = NULL, censored = NULL, weights = NULL) {
  as.data.frame(rust_result(product_limit_rust(
    as.double(losses), optional_arg(reporting_thresholds), optional_arg(censored),
    optional_arg(weights)
  )))
}

#' @rdname product_limit
#' @export
goodness_of_fit <- function(severity, losses, reporting_thresholds = NULL, censored = NULL,
                            weights = NULL, truncated_above = NULL) {
  r <- rust_result(goodness_of_fit_rust(
    severity@ptr, as.double(losses), optional_arg(reporting_thresholds),
    optional_arg(censored), optional_arg(weights), optional_arg(truncated_above)
  ))
  list(
    table = data.frame(x = r$x, at_risk = r$at_risk, survival = r$survival,
                       model_survival = r$model_survival, model_quantile = r$model_quantile),
    max_distance = r$max_distance,
    ks_p_value = r$ks_p_value,
    tail_mean = r$tail_mean,
    tail_cv = r$tail_cv
  )
}

#' The p-value of a severity fit's KS distance by the parametric bootstrap
#'
#' `goodness_of_fit()`'s `ks_p_value` assumes a distribution fixed in
#' advance, and a fitted one lies closer to its own data, so that p-value is
#' too large. `ks_bootstrap()` fits `family`, draws `replicates` samples from
#' the fit under the same reporting thresholds, bounds from above and policy
#' limits, refits each with the same family (and `t`), and returns
#' `(1 + k) / (B + 1)`, `k` the replicates whose distance is at least the
#' data's among the `B` that refitted. Its Monte Carlo error is about
#' `sqrt(p (1 - p) / B)`.
#'
#' @inheritParams severity_fit
#' @param weights Whole numbers of losses, each drawn on its own.
#' @param limits Each loss's policy limit: a replicate loss above it is
#'   censored there. At least the loss, and equal to it where the loss is
#'   censored. `NULL`: a censored loss's limit is its own value and an
#'   uncensored loss has none; give it when uncensored losses had limits
#'   too.
#' @param replicates The number of bootstrap samples.
#' @param seed Generator seed: a non-negative whole number below 2^53.
#'   Replicate `b` draws from stream `b`, so the result does not depend on
#'   the number of threads.
#' @returns A list: `max_distance` (the fit's), `p_value`, `distances` (each
#'   refitted replicate's) and `failed` (replicates whose refit failed, left
#'   out).
#' @export
#' @examples
#' y <- c(120, 300, 450, 800, 1500, 2600, 4000, 650, 90, 2100)
#' ks_bootstrap("exponential", y, replicates = 199, seed = 1)$p_value
ks_bootstrap <- function(family, losses, reporting_thresholds = NULL, censored = NULL,
                         weights = NULL, truncated_above = NULL, t = NULL, limits = NULL,
                         replicates = 999, seed = 0) {
  rust_result(ks_bootstrap_rust(
    as.character(family), as.double(losses), optional_arg(reporting_thresholds),
    optional_arg(censored), optional_arg(weights), optional_arg(truncated_above),
    if (is.null(t)) NaN else as.double(t),
    if (is.null(limits)) double() else as.double(limits),
    as.double(replicates), as.double(seed)
  ))
}

#' Every fitted family's survival against the data's plotting positions
#'
#' `fit_curves()` is the table behind a chart of every fit against the data
#' on a log axis. The losses at or above `threshold` are sorted ascending;
#' `empirical` is the plotting position `(n - i + 0.5) / n` of the `i`-th
#' of the `n` (1 the smallest), never 0 at the largest as the product-limit
#' estimate is. Each family is fitted to those losses, each reported above
#' `threshold` (the Pareto families from it, as [severity_fit()] with `t`),
#' and its survival conditional on the threshold, `S(x) / S(threshold)`, is
#' a column, the columns in AIC order, lowest first; a family that fails to
#' fit is left out. More than `points` losses are thinned to the rows
#' `unique(round(seq(0, n - 1, length.out = points)))` as numpy computes
#' them (halves rounded to even, as R's `round()` does too), keeping the
#' smallest and largest; the plotting positions still count all `n`.
#'
#' @param losses Numeric vector; losses below `threshold` are dropped.
#' @param threshold The reporting threshold of every loss, and the Pareto
#'   families' `t`.
#' @param families Character vector of family names as for
#'   [severity_fit()]; `NULL` (default) for all nine: lognormal, gamma,
#'   weibull, loglogistic, exponential, burr, lomax, pareto, gen_pareto.
#' @param points The most rows, at least 2 (default 200).
#' @returns A data frame with `loss`, `empirical`, then one column per
#'   family in AIC order, named by the family.
#' @export
#' @examples
#' y <- c(1500, 2500, 4000, 10000, 1200, 3100, 800)
#' fit_curves(y, 1000, c("lognormal", "pareto"))
fit_curves <- function(losses, threshold, families = NULL, points = 200) {
  r <- rust_result(fit_curves_rust(
    as.double(losses), as.double(threshold),
    if (is.null(families)) character() else as.character(families), as.double(points)
  ))
  out <- data.frame(loss = r$loss, empirical = r$empirical)
  for (k in seq_along(r$families)) {
    out[[r$families[[k]]]] <- r$curves[[k]]
  }
  out
}

#' Fit a severity to grouped losses
#'
#' `grouped_fit()` fits a lognormal, gamma, Weibull, Burr or Lomax severity
#' to grouped losses, a count of losses in each size band, by maximum
#' likelihood on the bands (`method = "ml"`) or by minimum chi-square
#' (`"chi_square"`; Bahnemann, *Distributions for Actuaries*, section 2.4).
#' The losses are conditioned on lying within the bands: a first bound above
#' 0 is a deductible's truncation and a finite last bound a truncation from
#' above. The covariance is the inverse of the grouped data's Fisher
#' information, which both methods attain asymptotically.
#'
#' `grouped_goodness_of_fit()` evaluates any severity on the bands.
#'
#' `lev_distance_fit()` fits by minimizing `sum(w * (lev(x) - e)^2)`, the
#' weighted squared distance between the family's limited expected values
#' and the empirical ones `e` at the sizes `x` (Bahnemann's minimum
#' distance, section 2.5). Empirical limited means are exact from grouped
#' data with each band's total, and stay exact under a policy limit at or
#' above the last size.
#'
#' @param bounds The band bounds, one more than `counts`, non-negative and
#'   strictly increasing; only the last may be `Inf`.
#' @param counts The count (or any weight) in each band
#'   `(bounds[k], bounds[k + 1]]`.
#' @param method `"ml"` or `"chi_square"`.
#' @param sizes Positive, strictly increasing limits.
#' @param empirical The empirical limited expected value at each size.
#' @param weights Optional non-negative weights, 1 by default.
#' @param start Optional starting parameters in the family's order.
#' @param family `"lognormal"`, `"gamma"`, `"weibull"`, `"loglogistic"`,
#'   `"exponential"`, `"burr"` or `"lomax"`: the body families.
#' @inheritParams severity_fit
#' @inheritParams goodness_of_fit
#' @returns `grouped_fit()`: a list with `distribution`, named `parameters`
#'   and `standard_errors`, `covariance`, `chi_square`, `log_likelihood`,
#'   `expected` (the expected count in each band), `degrees_of_freedom`,
#'   `p_value` and `converged`. `grouped_goodness_of_fit()`: a list with
#'   `probabilities`, `expected`, `chi_square` and `log_likelihood`.
#'   `lev_distance_fit()`: a list with `distribution`, named `parameters`,
#'   `distance`, `fitted` (the limited means at `sizes`) and `converged`.
#' @export
#' @examples
#' bounds <- c(0, 1000, 1500, 2000, 2500, 3000, Inf)
#' counts <- c(42, 61, 47, 26, 14, 10)
#' grouped_fit("gamma", bounds, counts, "chi_square")$parameters
#' grouped_goodness_of_fit(gamma_distribution(3.907288, 397.931), bounds, counts)$chi_square
#' x <- c(500, 1000, 2000, 5000, 10000)
#' lev_distance_fit("lognormal", x, lev(lognormal(7, 1.2), x))$parameters
grouped_fit <- function(family, bounds, counts, method = "ml") {
  r <- rust_result(grouped_fit_rust(
    as.character(family), as.double(bounds), as.double(counts), as.character(method)
  ))
  list(
    distribution = wrap_dist(r$family, r$ptr), parameters = r$parameters,
    standard_errors = r$standard_errors,
    covariance = square_names(r$covariance, names(r$parameters)),
    chi_square = r$chi_square, log_likelihood = r$log_likelihood, expected = r$expected,
    degrees_of_freedom = r$degrees_of_freedom, p_value = r$p_value, converged = r$converged
  )
}

#' @rdname grouped_fit
#' @export
grouped_goodness_of_fit <- function(severity, bounds, counts) {
  rust_result(grouped_goodness_of_fit_rust(severity@ptr, as.double(bounds), as.double(counts)))
}

#' @rdname grouped_fit
#' @export
lev_distance_fit <- function(family, sizes, empirical, weights = NULL, start = NULL) {
  r <- rust_result(lev_distance_fit_rust(
    as.character(family), as.double(sizes), as.double(empirical), optional_arg(weights),
    optional_arg(start)
  ))
  list(
    distribution = wrap_dist(r$family, r$ptr), parameters = r$parameters,
    distance = r$distance, fitted = r$fitted, converged = r$converged
  )
}

#' Fit a severity to target statistics
#'
#' `target_fit()` fits a lognormal, gamma, Weibull, Burr, Lomax, loglogistic
#' or exponential severity to summary figures, for when there are target
#' statistics and no data: a mean, a standard deviation, a coefficient of
#' variation, a skewness, an excess kurtosis and quantiles, each with a
#' weight. It minimizes `sum(w * ((fitted - target) / target)^2)`. The error
#' is relative, so a target of zero is refused. At least as many targets
#' with a positive weight as the family has parameters are needed, and one
#' of them a mean, a standard deviation or a quantile, which fix the scale.
#'
#' The skewness and the excess kurtosis exist in closed form for these
#' families. A candidate at which a targeted moment does not exist (a Burr
#' whose `alpha * gamma` is at most 3 has no skewness) is not a fit, and
#' neither is one at which rounding may leave an error above 1e-6 in a
#' targeted statistic. The fit that is returned need not meet the targets:
#' read `objective` and `table`. `converged` says that the search stopped,
#' not that the targets are met: targets that no member of the family meets
#' (a Lomax has a coefficient of variation above 1) end with a large
#' objective, converged or not.
#'
#' With `wrappers` the family stands under a truncation to a window, a
#' scale and a shift or policy limits, whose terms are given and stay as
#' they are: the targets are then statistics of the wrapped loss (the mean
#' and a percentile of losses above a deductible and capped at a limit,
#' say) and the fit estimates the family's parameters inside the wrappers.
#' Under a truncation or policy limits the skewness and the excess kurtosis
#' are [skewness()] and [excess_kurtosis()] of the wrapped loss, which
#' integrate its survival function at every candidate. An invalid wrapper
#' (a window that has no probability, weights that do not match the limits)
#' is an error before any fitting. A candidate under which a truncation's
#' window holds less than about 1e-8 of the probability on its side of the
#' candidate's median keeps too few digits and is not a fit; the fit fails
#' if every start is one, and the narrower the window, the longer the fit.
#'
#' @param family `"lognormal"`, `"gamma"`, `"weibull"`, `"burr"`, `"lomax"`,
#'   `"loglogistic"` or `"exponential"`.
#' @param mean,std_dev,cv Optional positive targets: the mean, the standard
#'   deviation and the coefficient of variation.
#' @param skewness,excess_kurtosis Optional targets, not zero.
#' @param probs,quantiles Optional quantile targets, two vectors of one
#'   length: the probabilities, strictly between 0 and 1, and the positive
#'   value at each.
#' @param weights Optional weights (not negative, 1 by default) of the
#'   targets that are not quantiles: a named numeric vector whose names are
#'   among `"mean"`, `"std_dev"`, `"cv"`, `"skewness"` and
#'   `"excess_kurtosis"`. A name whose target is not given is an error.
#' @param quantile_weights Optional weights of the quantile targets, one for
#'   each of `probs`.
#' @param start Optional starting parameters in the family's order, tried
#'   before the starts built from the targets.
#' @param wrappers Optional fixed wrappers, applied to the family in the
#'   order given: a list of named lists, each with `kind` and that kind's
#'   two terms. `list(kind = "truncated", lower = , upper = )` is the loss
#'   given `lower < X <= upper`, as [truncated_distribution()] (`upper` may
#'   be `Inf`); `list(kind = "affine", scale = , shift = )` is
#'   `scale * X + shift`, as [affine_distribution()] (the shift may be
#'   negative, and the mean and quantile targets stay positive under it);
#'   `list(kind = "policy_limits", limits = , weights = )` is `min(X, L)`
#'   with the limit drawn by weight, as [policy_limits_distribution()].
#' @returns A list with `family`, `distribution`, `inner`, `wrappers`, named
#'   `parameters`, `objective` (the minimized sum), `converged`, `table` and
#'   `statistics`. `distribution` is the fitted distribution, whose
#'   statistics the targets are: the fitted member of the family under the
#'   wrappers. `inner` is that member itself, whose `parameters` these are,
#'   and `wrappers` the wrappers as they went to the fit; with no wrappers
#'   `inner` is the same distribution and `wrappers` an empty list.
#'   `table` is a data frame with one row per target, in the order of the
#'   arguments and the quantiles by increasing probability: `statistic`,
#'   `probability` (`NA` unless a quantile), `target`, `fitted`,
#'   `relative_error` and `weight`. `statistics` is the fitted
#'   distribution's `mean`, `std_dev`, `cv`, `skewness` and
#'   `excess_kurtosis`, targeted or not. A statistic is `NA` where it does
#'   not exist (a moment the family lacks at these parameters) or where
#'   rounding may leave an error above 1e-6 in it: for a Weibull, Burr, Lomax
#'   or loglogistic, an excess kurtosis below a coefficient of variation of
#'   about 0.8%, a skewness below about 0.1%, and any moment of a Burr or
#'   Lomax whose `alpha` is above about 1e8. In `table`, only a target with
#'   a weight of zero can have an `NA` fitted value.
#' @seealso [grouped_fit()] and [severity_fit()], which fit to data.
#' @export
#' @examples
#' # A lognormal with mean 100 and coefficient of variation 1 has skewness 4.
#' fit <- target_fit("lognormal", mean = 100, cv = 1)
#' fit$statistics[["skewness"]]
#' target_fit("weibull", probs = c(0.5, 0.99), quantiles = c(1000, 9000))$table
#' # Losses capped at 250 with a mean of 100 after the cap: the exponential
#' # before the cap has a larger mean.
#' cap <- list(kind = "policy_limits", limits = 250, weights = 1)
#' fit <- target_fit("exponential", mean = 100, wrappers = list(cap))
#' mean(fit$distribution)
#' mean(fit$inner)
target_fit <- function(family, mean = NULL, std_dev = NULL, cv = NULL, skewness = NULL,
                       excess_kurtosis = NULL, probs = NULL, quantiles = NULL, weights = NULL,
                       quantile_weights = NULL, start = NULL, wrappers = NULL) {
  wrappers <- target_fit_wrappers(wrappers)
  moments <- list(mean = mean, std_dev = std_dev, cv = cv, skewness = skewness,
                  excess_kurtosis = excess_kurtosis)
  statistics <- names(moments)
  moments <- moments[!vapply(moments, is.null, logical(1))]
  target <- vapply(names(moments), function(name) {
    value <- as.double(moments[[name]])
    if (length(value) != 1L) stop(sprintf("%s must be one number", name), call. = FALSE)
    value
  }, 0)
  weight <- rep(1, length(moments))
  if (!is.null(weights)) {
    keys <- names(weights)
    if (is.null(keys)) keys <- rep("", length(weights))
    unknown <- keys[!keys %in% statistics]
    if (length(unknown) > 0) {
      stop(sprintf(paste0("the names of weights must be \"mean\", \"std_dev\", \"cv\", ",
                          "\"skewness\" or \"excess_kurtosis\", got \"%s\""), unknown[[1]]),
           call. = FALSE)
    }
    absent <- keys[!keys %in% names(moments)]
    if (length(absent) > 0) {
      stop(sprintf("weights names %s, which is no target", absent[[1]]), call. = FALSE)
    }
    if (anyDuplicated(keys) > 0) {
      stop(sprintf("weights names %s twice", keys[[anyDuplicated(keys)]]), call. = FALSE)
    }
    weight[match(keys, names(moments))] <- as.double(weights)
  }
  if (is.null(probs) != is.null(quantiles)) {
    stop("give both probs and quantiles, or neither", call. = FALSE)
  }
  if (is.null(probs) && !is.null(quantile_weights)) {
    stop("quantile_weights needs probs and quantiles", call. = FALSE)
  }
  probs <- as.double(probs)
  quantiles <- as.double(quantiles)
  if (length(probs) != length(quantiles)) {
    stop("probs and quantiles must have the same length", call. = FALSE)
  }
  quantile_weights <- if (is.null(quantile_weights)) rep(1, length(probs)) else as.double(quantile_weights)
  if (length(quantile_weights) != length(probs)) {
    stop("quantile_weights must have one weight for each of probs", call. = FALSE)
  }
  # The quantiles by increasing probability, each with its value and weight.
  rising <- order(probs)
  r <- rust_result(target_fit_rust(
    as.character(family),
    c(names(moments), rep("quantile", length(probs))),
    c(rep(NaN, length(moments)), probs[rising]),
    c(unname(target), quantiles[rising]),
    c(weight, quantile_weights[rising]),
    optional_arg(start),
    vapply(wrappers, function(w) w$kind, ""),
    lapply(wrappers, function(w) w[[2]]),
    lapply(wrappers, function(w) w[[3]])
  ))
  missing_as_na <- function(x) replace(x, is.nan(x), NA_real_)
  list(
    family = r$family, distribution = wrap_dist(r$dist_family, r$ptr),
    inner = wrap_dist(r$inner_family, r$inner_ptr), wrappers = wrappers,
    parameters = r$parameters, objective = r$objective, converged = r$converged,
    table = data.frame(
      statistic = r$statistic, probability = missing_as_na(r$probability), target = r$target,
      fitted = missing_as_na(r$fitted), relative_error = missing_as_na(r$relative_error),
      weight = r$weight
    ),
    statistics = missing_as_na(r$statistics)
  )
}

# The wrappers of target_fit() as a list of `list(kind, <term>, <term>)`,
# the two terms numeric and in the order the kind takes them.
target_fit_wrappers <- function(wrappers) {
  if (is.null(wrappers)) return(list())
  if (!is.list(wrappers) || is.data.frame(wrappers) || !is.null(wrappers$kind)) {
    stop("wrappers must be a list of named lists, each with kind", call. = FALSE)
  }
  terms <- list(truncated = c("lower", "upper"), affine = c("scale", "shift"),
                policy_limits = c("limits", "weights"))
  lapply(unname(wrappers), function(w) {
    kind <- if (is.list(w)) w$kind else NULL
    if (!is.character(kind) || length(kind) != 1L || !kind %in% names(terms)) {
      stop("a wrapper's kind must be \"truncated\", \"affine\" or \"policy_limits\"",
           call. = FALSE)
    }
    wanted <- terms[[kind]]
    absent <- setdiff(wanted, names(w))
    if (length(absent) > 0) {
      stop(sprintf("a wrapper of kind \"%s\" needs %s", kind, absent[[1]]), call. = FALSE)
    }
    unknown <- setdiff(names(w), c("kind", wanted))
    if (length(unknown) > 0 || length(w) != 3L) {
      stop(sprintf("a wrapper of kind \"%s\" takes %s and %s, not %s", kind, wanted[[1]], wanted[[2]],
                   if (length(unknown) > 0) unknown[[1]] else "an unnamed term"),
           call. = FALSE)
    }
    c(list(kind = kind), lapply(w[wanted], as.double))
  })
}

# A square matrix from Rust with `names` on both of its dimensions.
square_names <- function(m, names) {
  dimnames(m) <- list(names, names)
  m
}
