#' @include distributions.R
NULL

# The economic scenario generator and the multi-year projection
# (docs/design/esg-dfa.md, PR 5): the R half of the Python bindings in
# prospicio.esg. Paths come back as matrices of simulations by steps (the
# scenarios) or by years (the projection); paths and maturities are
# numbered from 1, steps from 0 (today).

esg_check <- function(x, class, what) {
  if (!S7::S7_inherits(x, class)) stop(sprintf("%s must be a %s", what, class@name), call. = FALSE)
  x
}

esg_optional <- function(x) if (is.null(x)) NaN else as.double(x)

esg_param <- function(i) {
  S7::new_property(S7::class_double, getter = function(self) self@ptr$parameters()[i])
}

#' Short rate models
#'
#' `vasicek()` is the Vasicek short rate, `dr = a (b - r) dt + sigma dW`;
#' `cir()` the Cox-Ingersoll-Ross one, `dr = a (b - r) dt + sigma sqrt(r) dW`;
#' `hull_white()` the Hull-White one-factor rate, fitted to an initial
#' curve given as annually compounded spot rates by maturity or as a
#' [svensson()] curve. Each is the `rate` of an [esg()].
#'
#' [mean()] and [variance()] give the rate's moments at `t` years,
#' `bond_price()` the price of a zero-coupon bond of maturity `tau` when the
#' rate is `r`, and `feller()` whether `2 a b >= sigma^2`, so a CIR rate
#' stays positive. A Hull-White model's [discount_factor()] and
#' [forward_rate()] read its initial curve.
#'
#' @param a The speed of mean reversion, positive.
#' @param b The long-run mean.
#' @param sigma The volatility, positive.
#' @param r0 The rate today (non-negative for `cir()`).
#' @param maturities,rates The initial curve as annually compounded spot
#'   rates by maturity.
#' @param svensson The initial curve as a [svensson()] curve, instead of
#'   `maturities` and `rates`.
#' @param model A `vasicek` or `cir`.
#' @param r The rate.
#' @param tau The bonds' maturities in years.
#' @returns `vasicek()`, `cir()`, `hull_white()`: the model, with its
#'   parameters as properties. `bond_price()`: one price per `tau`.
#'   `feller()`: `TRUE` or `FALSE`.
#' @param ptr Internal: an existing object to wrap.
#' @export
#' @examples
#' v <- vasicek(0.3, 0.04, 0.01, 0.02)
#' mean(v, 1)
#' variance(v, c(1, 5))
#' bond_price(v, 0.02, 5)
#' feller(cir(0.4, 0.03, 0.08, 0.02))
#' hw <- hull_white(0.1, 0.01, maturities = c(1, 10), rates = c(0.03, 0.04))
#' discount_factor(hw, 1)
vasicek <- S7::new_class(
  "vasicek",
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("EsgVasicek"),
    a = esg_param(1), b = esg_param(2), sigma = esg_param(3), r0 = esg_param(4)
  ),
  constructor = function(a, b, sigma, r0, ptr = NULL) {
    if (is.null(ptr)) {
      ptr <- rust_result(EsgVasicek$new(as.double(a), as.double(b), as.double(sigma), as.double(r0)))
    }
    S7::new_object(S7::S7_object(), ptr = ptr)
  }
)

#' @rdname vasicek
#' @export
cir <- S7::new_class(
  "cir",
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("EsgCir"),
    a = esg_param(1), b = esg_param(2), sigma = esg_param(3), r0 = esg_param(4)
  ),
  constructor = function(a, b, sigma, r0, ptr = NULL) {
    if (is.null(ptr)) {
      ptr <- rust_result(EsgCir$new(as.double(a), as.double(b), as.double(sigma), as.double(r0)))
    }
    S7::new_object(S7::S7_object(), ptr = ptr)
  }
)

#' @rdname vasicek
#' @export
hull_white <- S7::new_class(
  "hull_white",
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("EsgHullWhite"),
    a = esg_param(1), sigma = esg_param(2)
  ),
  constructor = function(a, sigma, maturities = NULL, rates = NULL, svensson = NULL, ptr = NULL) {
    if (is.null(ptr)) {
      if (!is.null(maturities) && !is.null(rates) && is.null(svensson)) {
        ptr <- rust_result(EsgHullWhite$from_spot(as.double(a), as.double(sigma),
                                                  as.double(maturities), as.double(rates)))
      } else if (is.null(maturities) && is.null(rates) && !is.null(svensson)) {
        if (!inherits(svensson, "prospicio::svensson")) stop("svensson must be a svensson", call. = FALSE)
        ptr <- rust_result(EsgHullWhite$from_svensson(as.double(a), as.double(sigma), svensson@ptr))
      } else {
        stop("give the initial curve as maturities and rates, or as svensson", call. = FALSE)
      }
    }
    S7::new_object(S7::S7_object(), ptr = ptr)
  }
)

#' @rdname vasicek
#' @export
bond_price <- function(model, r, tau) {
  if (!S7::S7_inherits(model, vasicek) && !S7::S7_inherits(model, cir)) {
    stop("model must be a vasicek or a cir", call. = FALSE)
  }
  model@ptr$bond_price(as.double(r), as.double(tau))
}

#' @rdname vasicek
#' @export
feller <- function(model) esg_check(model, cir, "model")@ptr$feller()

#' A Nelson-Siegel-Svensson curve
#'
#' A curve of continuously compounded spot rates with parameters `beta0` to
#' `beta3` and `tau1`, `tau2`, given or fitted to spot yields by maturity
#' (least squares). [spot_rate()], [forward_rate()] and [discount_factor()]
#' read it.
#'
#' @param beta `beta0` to `beta3`.
#' @param tau `tau1` and `tau2`, positive.
#' @param maturities,yields Spot yields by maturity, for `svensson_fit()`.
#' @returns A `svensson`, with properties `beta` and `tau`.
#' @param ptr Internal: an existing object to wrap.
#' @export
#' @examples
#' s <- svensson(c(0.04, -0.02, 0.01, 0), c(2, 8))
#' spot_rate(s, 30)
#' m <- c(1, 2, 5, 10, 20, 30)
#' spot_rate(svensson_fit(m, spot_rate(s, m)), 7)
svensson <- S7::new_class(
  "svensson",
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("EsgSvensson"),
    beta = S7::new_property(S7::class_double, getter = function(self) self@ptr$beta()),
    tau = S7::new_property(S7::class_double, getter = function(self) self@ptr$tau())
  ),
  constructor = function(beta, tau, ptr = NULL) {
    if (is.null(ptr)) ptr <- rust_result(EsgSvensson$new(as.double(beta), as.double(tau)))
    S7::new_object(S7::S7_object(), ptr = ptr)
  }
)

#' @rdname svensson
#' @export
svensson_fit <- function(maturities, yields) {
  svensson(ptr = rust_result(EsgSvensson$fit(as.double(maturities), as.double(yields))))
}

#' Read a curve
#'
#' `spot_rate()` is a [svensson()] curve's continuously compounded spot rate
#' at maturity `m` years, `forward_rate()` its instantaneous forward rate
#' and `discount_factor()` its discount factor; for a [hull_white()] model,
#' the forward rate and discount factor of its initial curve.
#'
#' @param curve A `svensson` (or, except for `spot_rate()`, a `hull_white`).
#' @param m Maturities in years.
#' @returns One value per `m`.
#' @export
#' @examples
#' s <- svensson(c(0.04, -0.02, 0.01, 0), c(2, 8))
#' spot_rate(s, c(1, 10))
#' forward_rate(s, 10)
#' discount_factor(s, 10)
spot_rate <- function(curve, m) esg_check(curve, svensson, "curve")@ptr$spot(as.double(m))

esg_curve <- function(curve) {
  if (!S7::S7_inherits(curve, svensson) && !S7::S7_inherits(curve, hull_white)) {
    stop("curve must be a svensson or a hull_white", call. = FALSE)
  }
  curve
}

#' @rdname spot_rate
#' @export
forward_rate <- function(curve, m) esg_curve(curve)@ptr$forward(as.double(m))

#' @rdname spot_rate
#' @export
discount_factor <- function(curve, m) esg_curve(curve)@ptr$discount(as.double(m))

#' Economic and superimposed inflation
#'
#' `esg_inflation()` is economic inflation, an Ornstein-Uhlenbeck rate,
#' `di = kappa (mean - i) dt + sigma dW`, and `superimposed_inflation()` the
#' claims inflation above it, an AR(1) by year,
#' `s_t = mean + persistence (s_(t-1) - mean) + sigma e_t`. Each can join
#' an [esg()].
#'
#' [mean()] and [variance()] give the rate's moments at `t` years (the
#' superimposed excess's variance after `t` whole years),
#' [stationary_variance()] its variance in the long run, and
#' `inflation_index_mean()`, `inflation_log_index_mean()` and
#' `inflation_log_index_variance()` the moments of the price index at `t`
#' years.
#'
#' @param kappa The speed of mean reversion, positive.
#' @param mean The long-run rate (the long-run excess for
#'   `superimposed_inflation()`).
#' @param sigma The volatility (the shock's standard deviation),
#'   non-negative.
#' @param i0 The rate today.
#' @param persistence In `(-1, 1)`.
#' @param x An `esg_inflation`.
#' @param t Times in years.
#' @returns The model, with its parameters as properties; the moment
#'   functions give one value per `t`.
#' @export
#' @examples
#' i <- esg_inflation(0.5, 0.025, 0.01, 0.03)
#' mean(i, 1)
#' inflation_index_mean(i, 1)
#' stationary_variance(superimposed_inflation(0.01, 0.5, 0.01))
esg_inflation <- S7::new_class(
  "esg_inflation",
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("EsgInflation"),
    kappa = esg_param(1), mean = esg_param(2), sigma = esg_param(3), i0 = esg_param(4)
  ),
  constructor = function(kappa, mean, sigma, i0) {
    ptr <- rust_result(EsgInflation$new(as.double(kappa), as.double(mean), as.double(sigma),
                                        as.double(i0)))
    S7::new_object(S7::S7_object(), ptr = ptr)
  }
)

#' @rdname esg_inflation
#' @export
superimposed_inflation <- S7::new_class(
  "superimposed_inflation",
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("EsgSuperimposed"),
    mean = esg_param(1), persistence = esg_param(2), sigma = esg_param(3)
  ),
  constructor = function(mean, persistence, sigma) {
    ptr <- rust_result(EsgSuperimposed$new(as.double(mean), as.double(persistence),
                                           as.double(sigma)))
    S7::new_object(S7::S7_object(), ptr = ptr)
  }
)

#' @rdname esg_inflation
#' @export
inflation_index_mean <- function(x, t) esg_check(x, esg_inflation, "x")@ptr$index_mean(as.double(t))

#' @rdname esg_inflation
#' @export
inflation_log_index_mean <- function(x, t) {
  esg_check(x, esg_inflation, "x")@ptr$log_index_mean(as.double(t))
}

#' @rdname esg_inflation
#' @export
inflation_log_index_variance <- function(x, t) {
  esg_check(x, esg_inflation, "x")@ptr$log_index_variance(as.double(t))
}

#' An underwriting cycle
#'
#' An AR(2) on the log rate adequacy that scales each year's premium of a
#' [dfa_projection()],
#' `x_t - mean = phi1 (x_(t-1) - mean) + phi2 (x_(t-2) - mean) + sigma e_t`,
#' from `x_0 = x_(-1) = x0`. [mean()] and [variance()] give `x_t` for whole
#' years `t`, [stationary_variance()] the long-run variance.
#'
#' @param mean The long-run mean.
#' @param phi1,phi2 The autoregressive coefficients, stationary.
#' @param sigma The shock's standard deviation, non-negative.
#' @param x0 The value today and a year ago.
#' @returns An `underwriting_cycle`, with its parameters as properties and
#'   `period`, the cycle's period in years (`NA` when it does not
#'   oscillate).
#' @export
#' @examples
#' cyc <- underwriting_cycle(0, 1.2, -0.6, 0.05, 0)
#' cyc@period
#' variance(cyc, 1:3)
underwriting_cycle <- S7::new_class(
  "underwriting_cycle",
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("EsgCycle"),
    mean = esg_param(1), phi1 = esg_param(2), phi2 = esg_param(3), sigma = esg_param(4),
    x0 = esg_param(5),
    period = S7::new_property(S7::class_double, getter = function(self) {
      p <- self@ptr$period()
      if (is.nan(p)) NA_real_ else p
    })
  ),
  constructor = function(mean, phi1, phi2, sigma, x0) {
    ptr <- rust_result(EsgCycle$new(as.double(mean), as.double(phi1), as.double(phi2),
                                    as.double(sigma), as.double(x0)))
    S7::new_object(S7::S7_object(), ptr = ptr)
  }
)

#' Long-run variance of a process
#'
#' @param x An [esg_inflation()], [superimposed_inflation()] or
#'   [underwriting_cycle()].
#' @param ... Unused; for methods.
#' @returns A single number.
#' @export
#' @examples
#' stationary_variance(esg_inflation(0.5, 0.025, 0.01, 0.03))
stationary_variance <- S7::new_generic("stationary_variance", "x", function(x, ...) S7::S7_dispatch())

S7::method(stationary_variance, esg_inflation) <- function(x, ...) x@ptr$stationary_variance()
S7::method(stationary_variance, superimposed_inflation) <- function(x, ...) x@ptr$stationary_variance()
S7::method(stationary_variance, underwriting_cycle) <- function(x, ...) x@ptr$stationary_variance()

S7::method(mean, vasicek) <- function(x, t, ...) x@ptr$mean(as.double(t))
S7::method(mean, cir) <- function(x, t, ...) x@ptr$mean(as.double(t))
S7::method(mean, esg_inflation) <- function(x, t, ...) x@ptr$mean(as.double(t))
S7::method(mean, underwriting_cycle) <- function(x, t, ...) rust_result(x@ptr$mean_at(as.double(t)))
S7::method(variance, vasicek) <- function(dist, t, ...) dist@ptr$variance(as.double(t))
S7::method(variance, cir) <- function(dist, t, ...) dist@ptr$variance(as.double(t))
S7::method(variance, esg_inflation) <- function(dist, t, ...) dist@ptr$variance(as.double(t))
S7::method(variance, superimposed_inflation) <- function(dist, t, ...) {
  rust_result(dist@ptr$variance(as.double(t)))
}
S7::method(variance, underwriting_cycle) <- function(dist, t, ...) {
  rust_result(dist@ptr$variance_at(as.double(t)))
}

#' An economic scenario generator
#'
#' A short rate, and optionally economic and superimposed inflation with
#' correlated shocks (`docs/design/esg-dfa.md`). `esg_simulate()` draws
#' `sims` paths of `years` years from `seed`; path `s` draws from its own
#' stream, so a path is the same whatever the number of paths.
#'
#' @param rate A [vasicek()], [cir()] or [hull_white()].
#' @param inflation An [esg_inflation()], or `NULL`.
#' @param superimposed A [superimposed_inflation()], or `NULL`.
#' @param correlation The correlation matrix of the shocks, in the order
#'   short rate, inflation, superimposed, for the models given;
#'   independent when `NULL`.
#' @param step `"monthly"`, `"quarterly"` or `"annual"`.
#' @param maturities The maturities of the curve reported at each step, or
#'   `NULL`.
#' @param model An `esg`.
#' @param years,sims The horizon in years and the number of paths.
#' @param seed The seed.
#' @returns `esg()`: an `esg`. `esg_simulate()`: an [esg_scenarios].
#' @export
#' @examples
#' model <- esg(vasicek(0.3, 0.04, 0.01, 0.02),
#'              inflation = esg_inflation(0.5, 0.025, 0.01, 0.03),
#'              correlation = matrix(c(1, 0.4, 0.4, 1), 2), step = "annual")
#' sc <- esg_simulate(model, 5, 100, seed = 1)
#' dim(short_rates(sc))
esg <- S7::new_class(
  "esg",
  package = "prospicio",
  properties = list(ptr = S7::new_S3_class("EsgModel")),
  constructor = function(rate, inflation = NULL, superimposed = NULL, correlation = NULL,
                         step = "monthly", maturities = NULL) {
    if (!is.null(inflation)) inflation <- esg_check(inflation, esg_inflation, "inflation")@ptr
    if (!is.null(superimposed)) {
      superimposed <- esg_check(superimposed, superimposed_inflation, "superimposed")@ptr
    }
    rate_ptr <- if (S7::S7_inherits(rate, vasicek) || S7::S7_inherits(rate, cir) ||
                    S7::S7_inherits(rate, hull_white)) rate@ptr else NULL
    if (is.null(rate_ptr)) stop("rate must be a vasicek(), cir() or hull_white()", call. = FALSE)
    corr <- if (is.null(correlation)) numeric(0) else {
      correlation <- as.matrix(correlation)
      if (nrow(correlation) != ncol(correlation)) {
        stop("correlation must be a square matrix", call. = FALSE)
      }
      as.double(t(correlation))
    }
    ptr <- rust_result(EsgModel$new(rate_ptr, inflation, superimposed, corr, as.character(step),
                                    as.double(if (is.null(maturities)) numeric(0) else maturities)))
    S7::new_object(S7::S7_object(), ptr = ptr)
  }
)

#' Simulated economic paths
#'
#' From [esg_simulate()]. Each matrix has one row per path and one column
#' per step from today (`n_steps + 1` columns), except
#' `superimposed_excess()`, one column per year.
#'
#' * `short_rates()`: the short rate.
#' * `deflators()`: the stochastic discount factor `exp(-integral of r)`.
#' * `bond_prices()`: the price of the zero-coupon bond of the
#'   `maturity`-th of `x@maturities`.
#' * `inflation_rates()`: the economic inflation rate.
#' * `index_levels()`: the level of the claims or price index, 1 today.
#' * `superimposed_excess()`: the superimposed excess by year, years 1 to
#'   the horizon.
#' * `scenario_curve()`: the annually compounded spot curve of path `sim`
#'   at step `step` (0 today), a list of `maturities` and `rates`.
#'
#' @param ptr Internal.
#' @param x An `esg_scenarios`.
#' @param maturity The maturity's position in `x@maturities`, from 1.
#' @param index `"claims"` or `"price"`.
#' @param sim The path, from 1.
#' @param step The step, from 0 (today) to `x@n_steps`.
#' @returns An `esg_scenarios` has properties `n_sims`, `n_steps`, `step`
#'   (its name), `times` (in years, from 0) and `maturities`.
#' @export
#' @examples
#' model <- esg(vasicek(0.3, 0.04, 0.01, 0.02),
#'              inflation = esg_inflation(0.5, 0.025, 0.02, 0.03),
#'              step = "quarterly", maturities = c(1, 5))
#' sc <- esg_simulate(model, 3, 50, seed = 4)
#' sc@times[1:3]
#' dim(index_levels(sc, "price"))
#' scenario_curve(sc, 1, 0)
esg_scenarios <- S7::new_class(
  "esg_scenarios",
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("EsgScenarios"),
    n_sims = S7::new_property(S7::class_double, getter = function(self) self@ptr$n_sims()),
    n_steps = S7::new_property(S7::class_double, getter = function(self) self@ptr$n_steps()),
    step = S7::new_property(S7::class_character, getter = function(self) self@ptr$step()),
    times = S7::new_property(S7::class_double, getter = function(self) self@ptr$times()),
    maturities = S7::new_property(S7::class_double, getter = function(self) self@ptr$maturities())
  ),
  constructor = function(ptr) S7::new_object(S7::S7_object(), ptr = ptr)
)

#' @rdname esg
#' @export
esg_simulate <- function(model, years, sims, seed) {
  model <- esg_check(model, esg, "model")
  esg_scenarios(rust_result(model@ptr$simulate(as.double(years), as.double(sims), as.double(seed))))
}

esg_sc <- function(x) esg_check(x, esg_scenarios, "x")

#' @rdname esg_scenarios
#' @export
short_rates <- function(x) rust_result(esg_sc(x)@ptr$short_rates())

#' @rdname esg_scenarios
#' @export
deflators <- function(x) rust_result(esg_sc(x)@ptr$deflators())

#' @rdname esg_scenarios
#' @export
bond_prices <- function(x, maturity) rust_result(esg_sc(x)@ptr$bond_prices(as.double(maturity) - 1))

#' @rdname esg_scenarios
#' @export
inflation_rates <- function(x) rust_result(esg_sc(x)@ptr$inflation_rates())

#' @rdname esg_scenarios
#' @export
index_levels <- function(x, index = "claims") {
  rust_result(esg_sc(x)@ptr$index_levels(as.character(index)))
}

#' @rdname esg_scenarios
#' @export
superimposed_excess <- function(x) rust_result(esg_sc(x)@ptr$superimposed())

#' @rdname esg_scenarios
#' @export
scenario_curve <- function(x, sim, step) {
  rust_result(esg_sc(x)@ptr$curve(as.double(sim) - 1, as.double(step)))
}

#' A company's multi-year projection
#'
#' A projection along economic scenarios (`docs/design/esg-dfa.md`):
#' premium and expenses at the start of each year, the year's new losses
#' scaled by the path's index and paid on a pattern, the opening reserves'
#' run-off, investment income on cash and bond buckets, tax, dividends and
#' injections. `run_projection()` runs it along an [esg_scenarios] (path
#' `s` on scenario path `s`), or without an economy (no investment return
#' and an index of 1) when `scenarios` is `NULL`.
#'
#' @param losses The new losses in base money, a matrix with one row per
#'   path and one column per year.
#' @param opening_assets The assets today.
#' @param premiums The premium of each year; none when `NULL`.
#' @param expense_ratio The expenses as a share of premium.
#' @param opening_reserves The opening reserves' payments in base money, at
#'   the end of each year from the first, or `NULL`.
#' @param payout The share of a year's losses paid at the end of that year
#'   and each later one; all in the year when `NULL`.
#' @param bonds Bond buckets: a matrix or data frame with columns `share`
#'   and `duration`; the rest is cash.
#' @param index The index that scales the losses: `"claims"` or `"price"`.
#' @param cycle An [underwriting_cycle()], or `NULL`.
#' @param cycle_seed The cycle's seed.
#' @param tax_rate The tax rate, or `NULL` for no tax.
#' @param carry_forward Carry a tax loss forward against later profits.
#' @param dividend_above,inject_below Capital rule ratios of
#'   `capital_basis`, or `NULL`.
#' @param capital_basis `"premium"` or `"reserves"`.
#' @param dependence The losses' rank dependence on the index growth:
#'   `"gaussian"`, `"t"`, or an Archimedean family (`"clayton"`,
#'   `"gumbel"`, `"frank"`, `"joe"`); independent when `NULL`.
#' @param dependence_parameter The copula's correlation or `theta`.
#' @param dependence_nu The t copula's degrees of freedom.
#' @param dependence_seed The dependence's seed.
#' @param projection A `dfa_projection`.
#' @param scenarios An [esg_scenarios], or `NULL`.
#' @returns `dfa_projection()`: a `dfa_projection`. `run_projection()`: a
#'   [projection_paths].
#' @export
#' @examples
#' p <- dfa_projection(rbind(c(60, 70, 80), c(50, 120, 40)), 200,
#'                     premiums = rep(100, 3), expense_ratio = 0.3, payout = c(0.5, 0.5))
#' paths <- run_projection(p)
#' projection_values(paths, "result")[2, ]
dfa_projection <- S7::new_class(
  "dfa_projection",
  package = "prospicio",
  properties = list(ptr = S7::new_S3_class("DfaProjection")),
  constructor = function(losses, opening_assets, premiums = NULL, expense_ratio = 0,
                         opening_reserves = NULL, payout = NULL, bonds = NULL,
                         index = "claims", cycle = NULL, cycle_seed = 0, tax_rate = NULL,
                         carry_forward = TRUE, dividend_above = NULL, inject_below = NULL,
                         capital_basis = "premium", dependence = NULL,
                         dependence_parameter = 0, dependence_nu = NULL, dependence_seed = 0) {
    losses <- as.matrix(losses)
    storage.mode(losses) <- "double"
    vec <- function(x) if (is.null(x)) numeric(0) else as.double(x)
    if (is.null(bonds)) {
      shares <- numeric(0)
      durations <- numeric(0)
    } else {
      bonds <- as.data.frame(bonds)
      if (!all(c("share", "duration") %in% names(bonds))) {
        stop("bonds must have columns share and duration", call. = FALSE)
      }
      shares <- as.double(bonds$share)
      durations <- as.double(bonds$duration)
    }
    if (!is.null(cycle)) cycle <- esg_check(cycle, underwriting_cycle, "cycle")@ptr
    ptr <- rust_result(DfaProjection$new(
      as.double(t(losses)), as.double(nrow(losses)), as.double(ncol(losses)),
      as.double(opening_assets), vec(premiums), as.double(expense_ratio),
      vec(opening_reserves), vec(payout), shares, durations, as.character(index), cycle,
      as.double(cycle_seed), esg_optional(tax_rate), isTRUE(carry_forward),
      esg_optional(dividend_above), esg_optional(inject_below), as.character(capital_basis),
      if (is.null(dependence)) "" else as.character(dependence),
      as.double(dependence_parameter), esg_optional(dependence_nu), as.double(dependence_seed)
    ))
    S7::new_object(S7::S7_object(), ptr = ptr)
  }
)

#' A projection's paths
#'
#' From [run_projection()]. `projection_values()` gives a line (one of
#' `projection_lines()`, as `"surplus"`) by path and year.
#' `ruin_probability()` is the probability that the surplus before capital
#' falls below zero at a year end within `horizon` years, with its standard
#' error. `capital_breach()` is the probability that it falls below the
#' required capital: a fixed amount, amounts by year, or a ratio of the
#' premium or the reserves when `basis` is given, with `shortfall`, the
#' mean largest shortfall on the paths that breach (`NA` when none do).
#'
#' @param ptr Internal.
#' @param x A `projection_paths`.
#' @param line A line's name.
#' @param horizon The years to look over.
#' @param capital An amount, amounts by year, or with `basis` a ratio.
#' @param basis `NULL`, `"premium"` or `"reserves"`.
#' @returns A `projection_paths` has properties `n_sims`, `years` and
#'   `opening_surplus` (assets less the opening reserves).
#'   `projection_values()`: a matrix. `ruin_probability()`: a list of
#'   `probability` and `standard_error`; `capital_breach()` adds
#'   `shortfall`.
#' @export
#' @examples
#' p <- dfa_projection(rbind(c(60, 70, 80), c(50, 120, 40)), 200,
#'                     premiums = rep(100, 3), expense_ratio = 0.3, payout = c(0.5, 0.5))
#' paths <- run_projection(p)
#' projection_lines()
#' ruin_probability(paths, 3)
#' capital_breach(paths, 3, 1.5, basis = "premium")
projection_paths <- S7::new_class(
  "projection_paths",
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("DfaPaths"),
    n_sims = S7::new_property(S7::class_double, getter = function(self) self@ptr$n_sims()),
    years = S7::new_property(S7::class_double, getter = function(self) self@ptr$years()),
    opening_surplus = S7::new_property(S7::class_double,
                                       getter = function(self) self@ptr$opening_surplus())
  ),
  constructor = function(ptr) S7::new_object(S7::S7_object(), ptr = ptr)
)

#' @rdname dfa_projection
#' @export
run_projection <- function(projection, scenarios = NULL) {
  projection <- esg_check(projection, dfa_projection, "projection")
  if (!is.null(scenarios)) scenarios <- esg_check(scenarios, esg_scenarios, "scenarios")@ptr
  projection_paths(rust_result(projection@ptr$run(scenarios)))
}

esg_paths <- function(x) esg_check(x, projection_paths, "x")

#' @rdname projection_paths
#' @export
projection_lines <- function() DfaPaths$lines()

#' @rdname projection_paths
#' @export
projection_values <- function(x, line) rust_result(esg_paths(x)@ptr$values(as.character(line)))

#' @rdname projection_paths
#' @export
ruin_probability <- function(x, horizon) rust_result(esg_paths(x)@ptr$ruin(as.double(horizon)))

#' @rdname projection_paths
#' @export
capital_breach <- function(x, horizon, capital, basis = NULL) {
  out <- rust_result(esg_paths(x)@ptr$breach(as.double(horizon), as.double(capital),
                                              if (is.null(basis)) "" else as.character(basis)))
  if (is.nan(out$shortfall)) out$shortfall <- NA_real_
  out
}
