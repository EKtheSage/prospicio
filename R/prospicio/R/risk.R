#' @include distributions.R
NULL

#' Distortion risk measure
#'
#' A concave distortion `g` of the survival function, giving the coherent
#' risk measure `rho(X) = integral of g(S(x)) dx`.
#'
#' | `kind` | `g(s)` for `0 < s < 1` | `param` |
#' |---|---|---|
#' | `"tvar"` | `min(s / (1 - p), 1)` | `p` in `[0, 1]` |
#' | `"wang"` | `pnorm(qnorm(s) + lambda)` | `lambda >= 0` |
#' | `"proportional_hazard"` | `s^rho` | `rho` in `(0, 1]` |
#' | `"dual_power"` | `1 - (1 - s)^beta` | `beta >= 1` |
#' | `"exponential"` | `(1 - exp(-k s)) / (1 - exp(-k))` | `k > 0` |
#' | `"ccoc"` | `min(1, d + (1 - d) s)`, `d = r / (1 + r)` | `0 <= r` |
#' | `"tsallis"` | `(alpha s - s^alpha) / (alpha - 1)`, `s (1 - log s)` at `alpha = 1` | `alpha > 0` |
#' | `"bitvar"` | `(1 - w) TVaR_p0 + w TVaR_p1` | `c(p0, p1, w)` |
#' | `"weighted_tvar"` | `sum(w_i min(s / (1 - p_i), 1))` | the levels `p_i`; `weights` the `w_i` |
#' | `"capped_linear"` | `min(1, r0 + slope s)` | `slope`, with `r0` |
#' | `"capped_log_linear"` | `min(1, exp(r0) s^b)` | `b` in `(0, 1]`, with `r0` |
#' | `"lep"` | `min(1, d0 + (1 - d0) s + (d - d0) sqrt(s (1 - s)))` | `r0 <= r`, with `r0` |
#' | `"linear_yield"` | `(r0 + (1 + r) s) / (1 + r0 + r s)` | `0 <= r`, with `r0` |
#' | `"beta"` | the Beta(a, b) distribution function | `c(a, b)`, `a <= 1 <= b` |
#'
#' `"ccoc"` is the constant cost of capital: the price of a loss `X` backed
#' by assets `max X` is `(E[X] + r max X) / (1 + r)`. It and the kinds with
#' `r0 > 0` put a probability mass on the largest outcome ([distortion_mass()]).
#' `"tsallis"`, the Beta(alpha, 1) mixture of TVaRs, prices at the mean plus
#' the cumulative residual Tsallis entropy of order `alpha` (`aggregate`
#' 2.1.0); `alpha = 2` is `dual_power(2)`.
#' See also [distortion_mixture()], [distortion_minimum()],
#' [distortion_convex()] and [calibrate_distortion()].
#'
#' @param kind The kind of distortion; see the table. `aggregate`'s short names
#'   `"ph"`, `"dual"`, `"exp"`, `"clin"`, `"cll"`, `"ly"` and `"wtdtvar"` are taken
#'   too, as in Python and Excel.
#' @param param The distortion's parameter or parameters.
#' @param weights For `"weighted_tvar"`, the weights of the levels in
#'   `param`: non-negative, summing to 1.
#' @param r0 For `"capped_linear"`, `"capped_log_linear"`, `"lep"` and
#'   `"linear_yield"`: the intercept, a minimum rate on line.
#' @param ptr Internal.
#' @returns A `distortion` object with `kind` and `param` properties, and
#'   `parameters`, the scalar parameters by name as the constructor takes
#'   them (for example `c(rho = 0.7)`, or `c(r0 = 0.1, slope = 2)`; empty for
#'   weighted TVaR, mixtures, minimums and convex envelopes), and
#'   `parameter`, the one parameter of a family with one (`NA` for a family
#'   with several or none), and `gini`, the Gini index `2 * integral(g) - 1`
#'   (0 for the mean, 1 for the maximum; see [distortion_from_gini()]). Use
#'   it with [risk_measure()] and [allocate()].
#' @export
#' @examples
#' d <- distortion("wang", 0.5)
#' d@parameters
#' d@parameter
#' risk_measure(sampled(c(10, 20, 30, 40, 50)), d)
#' distortion_g(distortion("dual_power", 2), 0.3)
#' distortion("tsallis", 3)@gini # 1 / (3 + 1)
#' risk_measure(sampled(c(1, 2, 3, 4)), distortion("ccoc", 0.25)) # (2.5 + 0.25 * 4) / 1.25
distortion <- S7::new_class(
  "distortion",
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("RiskDistortion"),
    kind = S7::new_property(S7::class_character, getter = function(self) self@ptr$kind()),
    param = S7::new_property(S7::class_double, getter = function(self) self@ptr$param()),
    parameters = S7::new_property(
      S7::class_double,
      getter = function(self) {
        p <- self@ptr$parameters()
        if (length(p) == 0) stats::setNames(numeric(), character()) else unlist(p)
      }
    ),
    parameter = S7::new_property(
      S7::class_double,
      getter = function(self) {
        p <- self@parameters
        if (length(p) == 1) unname(p) else NA_real_
      }
    ),
    gini = S7::new_property(S7::class_double, getter = function(self) self@ptr$gini())
  ),
  constructor = function(kind = c(
                           "tvar", "wang", "proportional_hazard", "dual_power", "exponential",
                           "ccoc", "tsallis", "bitvar", "weighted_tvar", "capped_linear",
                           "capped_log_linear", "lep", "linear_yield", "beta"
                         ),
                         param, weights = NULL, r0 = 0, ptr = NULL) {
    if (is.null(ptr)) {
      kind <- match.arg(option_alias(kind, distortion_kind_aliases), c(
        "tvar", "wang", "proportional_hazard", "dual_power", "exponential",
        "ccoc", "tsallis", "bitvar", "weighted_tvar", "capped_linear",
        "capped_log_linear", "lep", "linear_yield", "beta"
      ))
      ptr <- rust_result(RiskDistortion$new(
        kind, as.double(param), as.double(if (is.null(weights)) numeric() else weights),
        as.double(r0)
      ))
    }
    S7::new_object(S7::S7_object(), ptr = ptr)
  }
)

S7::method(print, distortion) <- function(x, ...) {
  cat(sprintf("<distortion> %s(%s)\n", x@kind, paste(format(x@param), collapse = ", ")))
  invisible(x)
}

#' Mixtures, minimums and convex hulls of distortions
#'
#' `distortion_mixture()` is the weighted average of distortions,
#' `distortion_minimum()` their pointwise minimum, and
#' `distortion_convex()` the smallest concave distortion above the points
#' `(s, g)`, for example layers' exceedance probabilities and their prices
#' per unit of limit (a cat bond's expected loss and its spread).
#'
#' @param distortions A list of [distortion] objects.
#' @param weights Non-negative weights summing to 1, one per distortion.
#' @param s,g The points, in the unit square with `g >= s`.
#' @returns A [distortion].
#' @export
#' @examples
#' d <- distortion_mixture(list(distortion("wang", 0.3), distortion("dual_power", 2)), c(0.5, 0.5))
#' distortion_g(d, 0.1)
#' distortion_g(distortion_convex(c(0.1, 0.5), c(0.3, 0.55)), 0.05) # 0.15
distortion_mixture <- function(distortions, weights) {
  ptrs <- lapply(distortions, function(d) d@ptr)
  distortion(ptr = rust_result(RiskDistortion$mixture(ptrs, as.double(weights))))
}

#' @rdname distortion_mixture
#' @export
distortion_minimum <- function(distortions) {
  ptrs <- lapply(distortions, function(d) d@ptr)
  distortion(ptr = rust_result(RiskDistortion$minimum(ptrs)))
}

#' @rdname distortion_mixture
#' @export
distortion_convex <- function(s, g) {
  distortion(ptr = rust_result(RiskDistortion$convex(as.double(s), as.double(g))))
}

#' Calibrate a distortion to a price
#'
#' The member of a family of distortions whose risk measure of `x` equals
#' `premium`. With `assets`, `x` is capped at the assets first, so the
#' premium prices `min(X, assets)`. The premium must lie strictly between
#' the (capped) mean and maximum. CCoC is solved in closed form; the other
#' families by bisection to full precision.
#'
#' @param family One of `"ccoc"`, `"proportional_hazard"` (`"ph"`),
#'   `"wang"`, `"tsallis"`, `"dual_power"` (`"dual"`), `"tvar"`, `"exponential"`,
#'   `"capped_linear"`, `"capped_log_linear"`, `"lep"` and `"linear_yield"`.
#' @param x A [sampled], [grid_distribution] or [predictive_distribution]
#'   (its total).
#' @param premium The target price.
#' @param assets Optional assets at which to cap the loss.
#' @param r0 The fixed `r0` of the families that have one.
#' @returns A [distortion].
#' @export
#' @examples
#' x <- sampled(c(22, 28, 36, 40, 40, 40, 40, 55, 65, 100))
#' calibrate_distortion("ccoc", x, (46.6 + 15) / 1.15) # r = 0.15
#' calibrate_distortion("proportional_hazard", x, (46.6 + 15) / 1.15)
calibrate_distortion <- function(family, x, premium, assets = NULL, r0 = 0) {
  a <- if (is.null(assets)) Inf else as.double(assets)
  distortion(ptr = rust_result(RiskDistortion$calibrate(
    family, x@ptr, as.double(premium), a, as.double(r0)
  )))
}

#' Calibrate a set of distortion families to a price
#'
#' Each family's member whose risk measure of `x` (capped at `assets` when
#' given) equals `premium`, as `aggregate`'s `calibrate_distortions`: by
#' default CCoC, PH, Wang, dual and TVaR; with `extended = TRUE` also
#' Tsallis, between Wang and dual (`aggregate` 2.1.0's extended set).
#'
#' @inheritParams calibrate_distortion
#' @param extended Add `"tsallis"` to the five standard families.
#' @param families Family names instead (not with `extended`).
#' @returns A named list of [distortion] objects, by family in order.
#' @export
#' @examples
#' x <- sampled(c(22, 28, 36, 40, 40, 40, 40, 55, 65, 100))
#' ds <- calibrate_distortions(x, (46.6 + 15) / 1.15, extended = TRUE)
#' names(ds)
#' ds$tsallis@parameter # 3.069
calibrate_distortions <- function(x, premium, assets = NULL, extended = FALSE, families = NULL) {
  if (!is.null(families) && isTRUE(extended)) {
    stop("give families or extended = TRUE, not both", call. = FALSE)
  }
  if (is.null(families)) {
    families <- if (isTRUE(extended)) {
      c("ccoc", "ph", "wang", "tsallis", "dual", "tvar")
    } else {
      c("ccoc", "ph", "wang", "dual", "tvar")
    }
  }
  a <- if (is.null(assets)) Inf else as.double(assets)
  ptrs <- rust_result(RiskDistortion$calibrate_all(
    as.character(families), x@ptr, as.double(premium), a
  ))
  lapply(ptrs, function(p) distortion(ptr = p))
}

#' The distortion with a given Gini index
#'
#' The member of a one-parameter family whose Gini index
#' `2 * integral(g) - 1` is `gini`, as `aggregate`'s `Distortion.from_gini`.
#' The members of different families with one index price a uniform loss
#' alike, at `(1 + gini) / 2`.
#'
#' | `family` | parameter from `G` |
#' |---|---|
#' | `"ccoc"` | \code{r = G / (1 - G)} |
#' | `"ph"` | `rho = (1 - G) / (1 + G)` |
#' | `"wang"` | `lambda = sqrt(2) qnorm((1 + G) / 2)` |
#' | `"tsallis"` | `alpha = 1 / G - 1` |
#' | `"dual"` | `beta = (1 + G) / (1 - G)` |
#' | `"tvar"` | `p = G` |
#' | `"exp"` | solved by bisection |
#'
#' @param family One of the families in the table.
#' @param gini In `(0, 1)`: 0 is the mean, 1 the maximum.
#' @returns A [distortion]; its `gini` property is the index.
#' @export
#' @examples
#' distortion_from_gini("tsallis", 0.25)@parameter # 3
#' distortion_from_gini("ph", 0.25)@parameter # 0.6
distortion_from_gini <- function(family, gini) {
  distortion(ptr = rust_result(RiskDistortion$from_gini(family, as.double(gini))))
}

#' Distortion mass, inverse and dual
#'
#' `distortion_mass()` is the probability mass the distortion puts on the
#' largest outcome, `g(0+)`; `distortion_g_inv()` the smallest `s` with
#' `g(s) >= y`; `distortion_g_dual()` the dual `1 - g(1 - s)`, which prices
#' the bid.
#'
#' @param d A [distortion].
#' @param y,s Probabilities in `[0, 1]`.
#' @returns A number, or a numeric vector.
#' @export
#' @examples
#' distortion_mass(distortion("ccoc", 0.25)) # 0.2
distortion_mass <- function(d) d@ptr$mass()

#' @rdname distortion_mass
#' @export
distortion_g_inv <- function(d, y) d@ptr$g_inv(as.double(y))

#' @rdname distortion_mass
#' @export
distortion_g_dual <- function(d, s) d@ptr$g_dual(as.double(s))

#' Distortion function and rank weights
#'
#' `distortion_g()` evaluates `g` at survival probabilities;
#' `distortion_weights()` gives the weight of each of `n` equally likely
#' values sorted ascending.
#'
#' @param d A [distortion].
#' @param s Survival probabilities in `[0, 1]`.
#' @param n Number of values.
#' @returns A numeric vector; the weights are non-negative and sum to 1.
#' @export
#' @examples
#' distortion_weights(distortion("tvar", 0.5), 4)
distortion_g <- function(d, s) d@ptr$g(as.double(s))

#' @rdname distortion_g
#' @export
distortion_weights <- function(d, n) rust_result(d@ptr$weights(as.double(n)))

#' Distortion risk measure of a distribution
#'
#' @param x A [sampled], [grid_distribution] or [predictive_distribution]
#'   (measured on its total).
#' @param distortion A [distortion].
#' @param ... Unused; for methods.
#' @returns A single number. `distortion("tvar", p)` gives the same value as
#'   [TVaR()].
#' @export
#' @examples
#' x <- sampled(c(1, 2, 3, 4))
#' risk_measure(x, distortion("tvar", 0.5))
#' risk_measure(grid_distribution(1, c(0.5, 0.25, 0.25)), distortion("proportional_hazard", 0.5))
risk_measure <- S7::new_generic("risk_measure", "x", function(x, distortion, ...) S7::S7_dispatch())

measure_impl <- function(x, distortion, ...) rust_result(distortion@ptr$measure(x@ptr), S7::S7_generic_call())
S7::method(risk_measure, sampled) <- measure_impl
S7::method(risk_measure, grid_distribution) <- measure_impl
S7::method(risk_measure, predictive_distribution) <- measure_impl

#' Allocate a risk measure to components
#'
#' Euler allocation by co-measure: simulations are ranked by their total,
#' and each component gets the distortion-weighted sum of its own draws.
#' The contributions add up to `risk_measure(x, distortion)`; for
#' `distortion("tvar", p)` they are the CoTVaRs,
#' `E[X_j | total in its top 1 - p]`. Simulations tied on the total share
#' their weights. The components must add up to the portfolio being
#' allocated.
#'
#' @param x A [predictive_distribution].
#' @param distortion A [distortion].
#' @param ... Unused; for methods.
#' @returns The `keys` data frame of `x` with a `contribution` column.
#' @export
#' @examples
#' pd <- predictive_distribution(
#'   matrix(c(1, 4, 2, 3, 2, 1, 5, 6), ncol = 2),
#'   data.frame(lob = c("motor", "property"))
#' )
#' allocate(pd, distortion("tvar", 0.5))
allocate <- S7::new_generic("allocate", "x", function(x, distortion, ...) S7::S7_dispatch())

S7::method(allocate, predictive_distribution) <- function(x, distortion, ...) {
  out <- x@keys
  out$contribution <- rust_result(distortion@ptr$allocate(x@ptr), S7::S7_generic_call())
  out
}

#' A results table's statistics
#'
#' The statistics a results table reports, in one call and under stated
#' conventions: `"Mean"`, `"SD"` (population, dividing by `n`), `"CoV"`
#' (`SD / Mean`; 0 when both are 0, `NaN` when only the mean is), `"Min"`,
#' `"Max"` and `"Variance"`, then `"Percentile <q>"` for each percentile,
#' `"TVaR <q>"` for each TVaR level and `"Mean + <k> SD"`, `"Mean - <k> SD"`
#' for each multiple, with levels in percent as given, so the names are
#' stable keys to join on.
#'
#' The excess of a percentile or of a TVaR over the mean (the 99.5th
#' percentile less the expected loss, say) is a cell too:
#' `"Percentile <q> - Mean"` for each of `var_excess_levels`, after the
#' percentiles, and `"TVaR <q> - Mean"` for each of `tvar_excess_levels`,
#' after the TVaRs, read under `quantile` and `tvar` as [var_excess()] and
#' [tvar_excess()] read them.
#'
#' @param x A numeric vector of draws, a [sampled] or a
#'   [predictive_distribution] (one row per component).
#' @param percentiles Percentiles, in percent, in `[0, 100]`.
#' @param tvar_levels TVaR levels in percent.
#' @param sd_multiples Multiples of the standard deviation.
#' @param var_excess_levels The levels, in percent, of the percentiles
#'   reported less the mean; none by default. They need not be among
#'   `percentiles`.
#' @param tvar_excess_levels The levels, in percent, of the TVaRs reported
#'   less the mean; none by default. They need not be among `tvar_levels`.
#' @param quantile `"inverted_cdf"` (the default, [VaR()]'s, R `type = 1`),
#'   `"linear"` (`quantile(type = 7)`, numpy's default) or `"kth_largest"`
#'   (the `k`-th largest draw, `k = max(1, floor((1 - p) n))`).
#' @param tvar `"exact"` (the default, [TVaR()]'s, mass `1/n` per draw),
#'   `"linear"` (the mean of the linear quantile function over `[p, 1]`) or
#'   `"whole_years"` (the mean of the `k` largest draws).
#' @returns For draws or a [sampled], a named numeric vector. For a
#'   [predictive_distribution], its `keys` data frame with one column per
#'   statistic.
#' @export
#' @examples
#' st <- statistics(c(1, 2, 3, 4), 50, tvar_levels = 50,
#'                  quantile = "linear", tvar = "linear")
#' st[c("Percentile 50", "TVaR 50")]
#' st <- statistics(c(1, 2, 3, 10), 75, tvar_levels = 50,
#'                  var_excess_levels = 75, tvar_excess_levels = 50)
#' st[c("Mean", "Percentile 75 - Mean", "TVaR 50 - Mean")]
statistics <- function(x, percentiles, tvar_levels = c(99, 99.5, 99.6, 99.8, 99.9, 99.99),
                       sd_multiples = c(1, 2, 3), quantile = "inverted_cdf", tvar = "exact",
                       var_excess_levels = double(), tvar_excess_levels = double()) {
  one <- function(draws) {
    st <- rust_result(statistics_rust(
      as.double(draws), as.double(percentiles), as.double(tvar_levels),
      as.double(sd_multiples), as.double(var_excess_levels), as.double(tvar_excess_levels),
      as.character(quantile), as.character(tvar)
    ))
    stats::setNames(st$values, st$names)
  }
  if (!S7::S7_inherits(x, predictive_distribution)) return(one(risk_draws(x)))
  keys <- x@keys
  rows <- lapply(seq_len(nrow(keys)), function(i) one(marginal(x, as.list(keys[i, , drop = FALSE]))@draws))
  cbind(keys, as.data.frame(do.call(rbind, rows), check.names = FALSE))
}

#' Bootstrap standard errors of a results table's statistics
#'
#' The standard error of every statistic [statistics()] reports, from the
#' per-simulation results alone. Each replicate draws the simulations with
#' replacement, one draw shared by every column so their joint structure is
#' kept, and reads the statistics from the resample counts on each column's
#' order, sorted once; a statistic's standard error is the sample SD
#' (dividing by `B - 1`) of its `replicates` values.
#'
#' With `hold_fixed`, each simulation keeps its fixed part (a tiled
#' catalogue's loss, say) and only the rest is resampled: replicate
#' simulation `i` is `hold_fixed[i] + (x - hold_fixed)[s_i]`, so the errors
#' are conditional on the fixed part.
#'
#' @param x A numeric vector of draws or a [sampled], a named list or data
#'   frame of numeric vectors of equal length, or a [predictive_distribution]
#'   (one row per component). A list's vectors and a distribution's
#'   components share each replicate's draw.
#' @param percentiles Percentiles, in percent, in `[0, 100]`.
#' @param replicates Number of replicates, at least 2.
#' @param seed Replicate `b` draws from stream `b` of `seed`.
#' @param hold_fixed `NULL`, or the fixed part of each column, of the same
#'   kind as `x`: a vector for a vector, a list with the same names for a
#'   list, a [predictive_distribution] with the same components for one.
#' @param tvar_levels,sd_multiples,quantile,tvar,var_excess_levels,tvar_excess_levels
#'   As for [statistics()].
#' @returns For draws or a [sampled], a named numeric vector of standard
#'   errors. For a list, a data frame with an `item` column and one column
#'   per statistic. For a [predictive_distribution], its `keys` data frame
#'   with one column per statistic.
#' @export
#' @examples
#' x <- (seq_len(1000) * 37) %% 1000
#' se <- bootstrap_se(x, 50, replicates = 200, seed = 7)
#' se["Mean"]
bootstrap_se <- function(x, percentiles, replicates = 200, seed = 0, hold_fixed = NULL,
                         tvar_levels = c(99, 99.5, 99.6, 99.8, 99.9, 99.99),
                         sd_multiples = c(1, 2, 3), quantile = "inverted_cdf", tvar = "exact",
                         var_excess_levels = double(), tvar_excess_levels = double()) {
  columns_of <- function(y, keys) {
    lapply(seq_len(nrow(keys)), function(i) marginal(y, as.list(keys[i, , drop = FALSE]))@draws)
  }
  if (S7::S7_inherits(x, predictive_distribution)) {
    keys <- x@keys
    columns <- columns_of(x, keys)
    fixed <- if (is.null(hold_fixed)) NULL else columns_of(hold_fixed, keys)
  } else if (is.list(x) && !S7::S7_inherits(x)) {
    columns <- lapply(x, as.double)
    fixed <- if (is.null(hold_fixed)) NULL else lapply(names(x), function(nm) {
      if (is.null(hold_fixed[[nm]])) stop(sprintf("hold_fixed has no %s", nm), call. = FALSE)
      as.double(hold_fixed[[nm]])
    })
  } else {
    columns <- list(risk_draws(x))
    fixed <- if (is.null(hold_fixed)) NULL else list(risk_draws(hold_fixed))
  }
  st <- rust_result(bootstrap_se_rust(
    unlist(columns), length(columns), if (is.null(fixed)) NULL else unlist(fixed),
    as.double(percentiles), as.double(tvar_levels), as.double(sd_multiples),
    as.double(var_excess_levels), as.double(tvar_excess_levels),
    as.character(quantile), as.character(tvar), as.double(replicates), as.double(seed)
  ))
  rows <- do.call(rbind, lapply(st$values, function(v) stats::setNames(v, st$names)))
  if (S7::S7_inherits(x, predictive_distribution)) {
    return(cbind(x@keys, as.data.frame(rows, check.names = FALSE)))
  }
  if (is.list(x) && !S7::S7_inherits(x)) {
    return(cbind(data.frame(item = names(x)), as.data.frame(rows, check.names = FALSE)))
  }
  rows[1, ]
}

#' Items read at a driver's percentiles
#'
#' Each item read at the driver's mean, percentiles and TVaRs: the item's
#' value on the simulation the driver's statistic selects, as a results table
#' reports a commission or a margin "at" each percentile of the loss ratio.
#' With `o` the driver's stable ascending order (`order(driver)`: ties keep
#' simulation order) and `h = q (n - 1)` for a level `q` in percent over 100,
#' `"Mean"` is the item on the first `o[i]` whose driver is at or above the
#' driver's mean, `"Percentile <q>"` the item on `o[i]` with `i` from `h` by
#' `rule` (0-based), and `"TVaR <q>"` the item's mean over `o[ceiling(h):]`
#' whatever the rule.
#'
#' @param items A [predictive_distribution] (every component is read), or a
#'   named list or data frame of numeric vectors of equal length.
#' @param driver The driver's draws; for a [predictive_distribution] also a
#'   component's key as a named list (as [marginal()] takes it), or `NULL`
#'   for its total.
#' @param percentiles Percentiles, in percent, in `[0, 100]`.
#' @param tvar_levels TVaR levels in percent.
#' @param rule `"round_half_even"` (the default: halves to the even index, as
#'   R's `round()` and Python's do), `"floor"` or `"ceil"`.
#' @param var_excess_levels,tvar_excess_levels The levels, in percent, of
#'   the cells `"Percentile <q> - Mean"` and `"TVaR <q> - Mean"`: the
#'   reading at that percentile or TVaR less this table's `"Mean"`, the item
#'   at the driver's mean and not the item's own mean. None by default.
#' @returns A data frame: for a [predictive_distribution] its `keys` with one
#'   column per statistic, otherwise an `item` column and one column per
#'   statistic.
#' @export
#' @examples
#' ulr <- c(0.6, 0.9, 0.5, 0.7, 0.8)
#' co_statistics(list(margin = c(0.3, 0, 0.4, 0.2, 0.1)), ulr, 62.5, tvar_levels = 62.5)
co_statistics <- function(items, driver, percentiles,
                          tvar_levels = c(99, 99.5, 99.6, 99.8, 99.9, 99.99),
                          rule = "round_half_even", var_excess_levels = double(),
                          tvar_excess_levels = double()) {
  pd <- S7::S7_inherits(items, predictive_distribution)
  if (pd) {
    m <- draw_matrix(items)
    if (is.null(driver)) {
      driver <- rowSums(m)
    } else if (is.list(driver)) {
      driver <- marginal(items, driver)@draws
    }
    columns <- lapply(seq_len(ncol(m)), function(j) m[, j])
  } else {
    columns <- as.list(items)
    if (is.null(names(columns)) || any(names(columns) == "")) stop("items must be named", call. = FALSE)
  }
  st <- rust_result(co_statistics_rust(
    as.double(driver), as.double(unlist(columns, use.names = FALSE)),
    as.double(percentiles), as.double(tvar_levels), as.double(var_excess_levels),
    as.double(tvar_excess_levels), as.character(rule)
  ))
  values <- st$values
  colnames(values) <- st$names
  values <- as.data.frame(values, check.names = FALSE)
  if (pd) return(cbind(items@keys, values))
  cbind(data.frame(item = names(columns)), values)
}

#' Risk ratios of a result
#'
#' Risk ratios of a per-simulation result such as a margin, where large is
#' good, about a threshold `t` and under named conventions: `"Sharpe"` is
#' `(mean - t) / sd` with the population SD; `"Sortino"` is `(mean - t)` over
#' the downside risk `sortino` names; `"Omega"` is the ratio `omega` names;
#' `"TVaR ratio <q>"` is `(mean - t) / TVaR_q(-x)`, the TVaR of the result
#' read as a loss (STARR), negative when even the worst outcomes are above
#' zero. A zero denominator gives `Inf` or `-Inf`, or `NaN` when the
#' numerator is 0 too.
#'
#' @param x A numeric vector of draws, a [sampled] or a
#'   [predictive_distribution] (one row per component).
#' @param threshold The threshold `t`.
#' @param sortino `"downside_deviation"` (the default: `sqrt(mean(pmin(x - t,
#'   0)^2))` over all simulations) or `"below_threshold_sd"` (the population
#'   SD of the values below `t` only, as a reference pricing model computes
#'   it; `NaN` when none is).
#' @param omega `"partial_moments"` (the default: `mean(pmax(x - t, 0)) /
#'   mean(pmax(t - x, 0))`) or `"count"` (`sum(x > t) / sum(x < t)`; values
#'   equal to `t` count in neither).
#' @param tvar_levels TVaR levels in percent.
#' @param tvar `"exact"` (the default), `"linear"` or `"whole_years"`, as for
#'   [statistics()].
#' @returns For draws or a [sampled], a named numeric vector. For a
#'   [predictive_distribution], its `keys` data frame with one column per
#'   ratio.
#' @export
#' @examples
#' risk_ratios(c(-2, -1, 1, 2, 5), sortino = "below_threshold_sd", omega = "count")
risk_ratios <- function(x, threshold = 0, sortino = "downside_deviation", omega = "partial_moments",
                        tvar_levels = 99, tvar = "exact") {
  one <- function(draws) {
    st <- rust_result(risk_ratios_rust(
      as.double(draws), as.double(threshold), as.character(sortino), as.character(omega),
      as.double(tvar_levels), as.character(tvar)
    ))
    stats::setNames(st$values, st$names)
  }
  if (!S7::S7_inherits(x, predictive_distribution)) return(one(risk_draws(x)))
  keys <- x@keys
  rows <- lapply(seq_len(nrow(keys)), function(i) one(marginal(x, as.list(keys[i, , drop = FALSE]))@draws))
  cbind(keys, as.data.frame(do.call(rbind, rows), check.names = FALSE))
}

#' Exponential-utility risk measures
#'
#' `entropic_risk()` is `(1 / theta) log E[exp(theta X)]`, the certainty
#' equivalent of a loss under exponential utility: it rises from the mean
#' (`theta -> 0`) to the largest value (`theta -> Inf`), and is
#' `mu + theta sigma^2 / 2` for a normal loss. `esscher_premium()` is
#' `E[X exp(h X)] / E[exp(h X)]`, the mean after tilting probability
#' towards large losses: the mean at `h = 0`, `mu + h sigma^2` for a normal
#' loss. Both treat the draws as equally likely.
#'
#' @param x A numeric vector of draws, a [sampled] or a
#'   [predictive_distribution] (measured on its total).
#' @param theta Risk aversion, positive.
#' @param h Esscher parameter.
#' @returns A single number.
#' @name exponential_utility
#' @examples
#' entropic_risk(c(0, 1), log(2))
#' esscher_premium(c(0, 1), log(3))
NULL

risk_draws <- function(x) {
  if (S7::S7_inherits(x, predictive_distribution)) return(x@ptr$total()$draws())
  if (S7::S7_inherits(x, sampled)) return(x@draws)
  as.double(x)
}

#' @rdname exponential_utility
#' @export
entropic_risk <- function(x, theta) rust_result(entropic_rust(risk_draws(x), as.double(theta)))

#' @rdname exponential_utility
#' @export
esscher_premium <- function(x, h) rust_result(esscher_rust(risk_draws(x), as.double(h)))

#' Systemic risk contributions
#'
#' `marginal_expected_shortfall()` is each component's mean over the
#' simulations where the total is in its worst `1 - p`; it equals
#' `allocate(x, distortion("tvar", p))` and adds up to the total's TVaR.
#' `esscher_allocation()` is each component's mean under the Esscher
#' transform of the total, `E[X_j exp(h S)] / E[exp(h S)]`; it adds up to
#' `esscher_premium(x, h)`. `covar()` is the total's VaR at level `q` over
#' the simulations where one component is at or above its own VaR at `p`
#' (Adrian and Brunnermeier's CoVaR, in the form of Girardi and Ergun):
#' compare it with `VaR(x, q)` to see how much that component's bad years
#' drag the portfolio.
#'
#' @param x A [predictive_distribution].
#' @param p Level in `[0, 1]`: the total's tail for
#'   `marginal_expected_shortfall()`, the component's distress for `covar()`.
#' @param h Esscher parameter.
#' @param key The component, a list with one entry per dimension.
#' @param q Level of the total's VaR.
#' @returns `marginal_expected_shortfall()` and `esscher_allocation()`: the
#'   `keys` data frame of `x` with a `contribution` column. `covar()`: a
#'   single number.
#' @name systemic_risk
#' @examples
#' pd <- predictive_distribution(
#'   matrix(c(1, 2, 3, 4, 0, 1, 5, 1), ncol = 2),
#'   data.frame(lob = c("a", "b"))
#' )
#' marginal_expected_shortfall(pd, 0.5)
#' esscher_allocation(pd, 0.1)
#' covar(pd, list(lob = "a"), 0.75, 0.5)
NULL

#' @rdname systemic_risk
#' @export
marginal_expected_shortfall <- function(x, p) {
  out <- x@keys
  out$contribution <- rust_result(mes_rust(x@ptr, as.double(p)))
  out
}

#' @rdname systemic_risk
#' @export
esscher_allocation <- function(x, h) {
  out <- x@keys
  out$contribution <- rust_result(esscher_allocation_rust(x@ptr, as.double(h)))
  out
}

#' @rdname systemic_risk
#' @export
covar <- function(x, key, p, q) {
  rust_result(covar_rust(x@ptr, as.list(key), as.double(p), as.double(q)))
}

#' Copulas
#'
#' Dependence structures that draw uniforms, one vector per simulation.
#' `gaussian_copula()` and `t_copula()` take a correlation matrix;
#' `t_copula()` adds joint extremes through its degrees of freedom.
#' `archimedean_copula()` is exchangeable: Clayton (lower-tail dependence),
#' Gumbel and Joe (upper-tail dependence) or Frank (none). Kendall's tau is
#' `(2 / pi) * asin(r)` for the Gaussian and t copulas, `theta / (theta + 2)`
#' for Clayton and `1 - 1 / theta` for Gumbel.
#'
#' @param correlation A symmetric correlation matrix, positive definite.
#' @param nu Degrees of freedom, positive.
#' @param family One of `"clayton"`, `"gumbel"`, `"frank"` and `"joe"`.
#' @param theta Positive for Clayton and Frank; at least 1 for Gumbel and Joe.
#' @param dim Number of dimensions.
#' @param ptr Internal: an existing copula to wrap.
#' @returns A `copula` object with `dimension` and `description` properties. Use
#'   it with [copula_sample()] and [copula_simulate()].
#' @export
#' @examples
#' r <- matrix(c(1, 0.5, 0.5, 1), 2)
#' copula_sample(gaussian_copula(r), 3, seed = 1)
#' t_copula(r, nu = 4)
#' archimedean_copula("clayton", 2, dim = 3)
#' nac <- nested_archimedean_copula("gumbel",
#'   nac_node(1.5, 1, list(nac_node(3, c(2, 3)), nac_node(2, c(4, 5)))))
#' copula_cdf(nac, c(1, 0.5, 1, 1, 1))
copula <- S7::new_class(
  "copula",
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("RiskCopula"),
    dimension = S7::new_property(S7::class_double, getter = function(self) self@ptr$dim()),
    description = S7::new_property(S7::class_character, getter = function(self) self@ptr$description())
  ),
  constructor = function(ptr) S7::new_object(S7::S7_object(), ptr = ptr)
)

S7::method(print, copula) <- function(x, ...) {
  cat(sprintf("<copula> %s, dimension %d\n", x@description, as.integer(x@dimension)))
  invisible(x)
}

#' @rdname copula
#' @export
gaussian_copula <- function(correlation) {
  correlation <- as.matrix(correlation)
  copula(rust_result(RiskCopula$gaussian(as.double(correlation), as.double(nrow(correlation)))))
}

#' @rdname copula
#' @export
t_copula <- function(correlation, nu) {
  correlation <- as.matrix(correlation)
  copula(rust_result(RiskCopula$student_t(
    as.double(correlation), as.double(nrow(correlation)), as.double(nu)
  )))
}

#' @rdname copula
#' @export
archimedean_copula <- function(family = c("clayton", "gumbel", "frank", "joe"), theta, dim = 2) {
  family <- match.arg(family)
  copula(rust_result(RiskCopula$archimedean(family, as.double(theta), as.double(dim))))
}

#' @rdname copula
#' @param tree For `nested_archimedean_copula()`, the root node, built with
#'   `nac_node(theta, leaves, children)`: `leaves` the dimensions (1, 2,
#'   ...) joined at this level and `children` a list of nested nodes. Every
#'   dimension appears once, every node has at least two members, and no
#'   child's `theta` is below its parent's. Clayton or Gumbel only.
#' @details `nested_archimedean_copula()` joins groups of dimensions by their
#'   own Archimedean copula and the groups by an outer one with weaker
#'   dependence, to any depth (McNeil 2008): Kendall's tau between two
#'   dimensions is that of the node where they first meet.
#' @export
nested_archimedean_copula <- function(family = c("clayton", "gumbel"), tree) {
  family <- match.arg(family)
  copula(rust_result(RiskCopula$nested(family, tree)))
}

#' @rdname copula
#' @param leaves,children See `tree`.
#' @export
nac_node <- function(theta, leaves = numeric(), children = list()) {
  list(as.double(theta), as.double(leaves), children)
}

#' Save and load copulas as JSON
#'
#' `copula_to_json()` writes a Gaussian, Student t, Archimedean, nested
#' Archimedean or vine copula as a versioned JSON document: its family and
#' parameters, numbers bit for bit. `copula_from_json()` reads it back as an
#' equal copula, which draws the same numbers from the same random number
#' seed.
#'
#' The Gaussian and Student t copulas save the Cholesky factor of their
#' correlation matrix, `factor`, so the reload does not factor it again. A
#' document written by hand or by another program may give the matrix
#' itself, `correlation`, in place of the factor. A nested Archimedean tree
#' is saved to 63 levels (the nodes from the root to the deepest node), the
#' depth the reader takes: `copula_to_json()` stops with an error for a
#' deeper one.
#'
#' A C- or D-vine from [vine_copula()] is saved as family `vine` with its
#' `kind` (`"canonical"` or `"drawable"`), its `order` (0-based, so one
#' less than the `order` given to [vine_copula()]), `trunc_level`, the
#' number of trees kept, and its pair copulas by tree; an R-vine from
#' [rvine_copula()] as family `r_vine` with its R-vine `matrix` (1-based,
#' as [rvine_structure()] gives it, 0 in the rows of the trees not kept),
#' `trunc_level` and its pair copulas. A C- or D-vine reloads as itself,
#' not as an R-vine.
#'
#' @param copula A [copula] from [gaussian_copula()], [t_copula()],
#'   [archimedean_copula()], [nested_archimedean_copula()], [vine_copula()]
#'   or [rvine_copula()].
#' @param text A document written by `copula_to_json()`.
#' @returns `copula_to_json()`: a single string. `copula_from_json()`: the
#'   [copula].
#' @export
#' @examples
#' c3 <- archimedean_copula("clayton", 2, dim = 3)
#' back <- copula_from_json(copula_to_json(c3))
#' identical(copula_sample(back, 2, seed = 1), copula_sample(c3, 2, seed = 1))
#' v <- vine_copula("c", 1:3, list(list(pair_copula("student", 0.5, nu = 4),
#'                                      pair_copula("clayton", 1.5, 180))))
#' identical(copula_sample(copula_from_json(copula_to_json(v)), 2, seed = 1),
#'           copula_sample(v, 2, seed = 1))
copula_to_json <- function(copula) {
  # The argument hides the class of its name, so the pointer is tested.
  # Other classes of the package (a tower, a panel, a GLM) have a `to_json`
  # of their own, which would write their document here.
  if (!inherits(copula@ptr, "RiskCopula")) stop("expected a copula", call. = FALSE)
  rust_result(copula@ptr$to_json())
}

#' @rdname copula_to_json
#' @export
copula_from_json <- function(text) {
  copula(rust_result(RiskCopula$from_json(as.character(text))))
}

#' The nearest correlation matrix
#'
#' A correlation matrix set by judgement, entry by entry, or put together
#' from blocks is often not positive definite, and [gaussian_copula()] and
#' [t_copula()] refuse it. `nearest_correlation()` returns the nearest
#' matrix in the Frobenius norm that is symmetric, has a unit diagonal and
#' has every eigenvalue at or above `min_eigenvalue`, and reports how far it
#' is from the matrix given. Nothing repairs a matrix silently: the copulas
#' keep refusing an invalid one.
#'
#' The method is Higham's alternating projections with Dykstra's correction
#' (Higham 2002, "Computing the nearest correlation matrix: a problem from
#' finance", IMA Journal of Numerical Analysis 22), without weights. With
#' `min_eigenvalue = 0` the result is Higham's, which is singular whenever
#' the matrix given, made symmetric and with its diagonal set to 1, is not
#' positive semi-definite, so the copulas refuse it or accept it only by
#' rounding; the small positive default makes it positive definite. The
#' eigenvalues of the result are at or above `min_eigenvalue` to rounding,
#' also when `max_iterations` was reached. Its entries are right to about
#' `tolerance`, or to about `1e-15` times the largest absolute entry of the
#' matrix given where that is more.
#'
#' A matrix that passes already (symmetric, a diagonal of exactly 1, entries
#' in `[-1, 1]`, the smallest eigenvalue at or above `min_eigenvalue`) comes
#' back bit for bit, with `changed` `FALSE` and no iterations, and so does a
#' result given back with the same `min_eigenvalue`. That test is against
#' `min_eigenvalue`, not against the copulas' own: a positive definite
#' matrix whose smallest eigenvalue is `1e-9` is moved under the default.
#'
#' @param matrix A square numeric matrix. It need not be symmetric or have a
#'   unit diagonal: the iteration starts from `(A + t(A)) / 2` with its
#'   diagonal set to 1, which has the same nearest matrix.
#' @param min_eigenvalue The floor on the eigenvalues of the result, in
#'   `[0, 1)`.
#' @param tolerance In `(0, 1)`. The iteration stops when the change of its
#'   unit-diagonal iterate over a sweep and that iterate's distance from the
#'   one with the eigenvalues raised are each at most this share of the
#'   iterate's Frobenius norm.
#' @param max_iterations The most sweeps. Reaching it is not an error:
#'   `converged` is `FALSE` and the last iterate is returned, brought to the
#'   floor.
#' @returns A list with `matrix` (symmetric, a diagonal of exactly 1, with
#'   the dimension names of the matrix given), `distance` (the Frobenius
#'   norm of the change from the matrix as given), `max_change` (the largest
#'   absolute change of an entry), `min_eigenvalue_before` (of
#'   `(A + t(A)) / 2`), `min_eigenvalue_after` (of the result),
#'   `iterations`, `converged` and `changed`.
#' @export
#' @examples
#' a <- matrix(c(1, 0.9, 0.9,
#'               0.9, 1, -0.9,
#'               0.9, -0.9, 1), 3, byrow = TRUE)
#' near <- nearest_correlation(a)
#' round(near$matrix, 6)
#' c(near$distance, near$max_change, near$min_eigenvalue_before)
#' gaussian_copula(near$matrix)
nearest_correlation <- function(matrix, min_eigenvalue = 1e-8, tolerance = 1e-10,
                                max_iterations = 1000) {
  a <- as.matrix(matrix)
  if (nrow(a) != ncol(a)) stop("matrix must be square", call. = FALSE)
  # Row by row, since the matrix given need not be symmetric; the result is.
  near <- rust_result(nearest_correlation_rust(as.double(t(a)), as.double(nrow(a)),
                                               as.double(min_eigenvalue), as.double(tolerance),
                                               as.double(max_iterations)))
  near$matrix <- array(near$matrix, dim(a), dimnames(a))
  near
}

#' Expand a correlation matrix between classes to their members
#'
#' The correlation matrix between the members of classes, from a matrix
#' between the classes, the class of each member and the correlation between
#' two members of one class. Entry `(i, j)` of the result is 1 on the
#' diagonal, `within` of the class for two different members of one class,
#' and the entry of `classes` for members of two different classes. A class
#' may have no member; its row of `classes` and its value of `within` are
#' then not used, and neither is the value of `within` for a class with one
#' member.
#'
#' Whether the result is positive definite is reported and is not an error,
#' so a matrix that is not can be passed to [nearest_correlation()] on
#' purpose. With `n` members in a class and `w` its value of `within`, the
#' eigenvalues of the result are `1 - w`, `n - 1` times for each class, and
#' those of the reduced matrix `B` over the classes that have members, which
#' has `1 + (n - 1) * w` on its diagonal and `sqrt(n_c * n_d) * classes[c, d]`
#' off it. So the result is positive definite exactly when `w < 1` for every
#' class with two or more members and `B` is positive definite. The flag is
#' decided from that rule, so within rounding of the boundary a copula's own
#' factorisation of the matrix can decide the other way.
#'
#' @param classes A square numeric matrix, the correlation matrix between
#'   the classes: exactly symmetric, with a diagonal of exactly 1 and entries
#'   in `[-1, 1]`. It need not be positive definite.
#' @param class_of The class of each member, in member order. A numeric
#'   vector holds indices into `classes` that count from one. A factor or a
#'   character vector holds class names, which are matched against the
#'   dimension names of `classes`: its row names, or its column names when it
#'   has no row names, and the two must agree when it has both. A factor is
#'   matched by its labels and never by its integer codes, since the order
#'   of its levels need not be the order of the matrix. The names of
#'   `class_of`, when it has them, become the dimension names of the result.
#' @param within The correlation between two members of one class, in
#'   `[-1, 1]`: one value for every class, or one value per class in the
#'   order of `classes`. When a vector of one value per class has names,
#'   they are class names, and each value goes to the class of its name
#'   whatever the order: `classes` must then have dimension names (as for a
#'   `class_of` of names), and every class its name. The name of a single
#'   value is not used.
#' @returns A list with `matrix` (one row per member: exactly symmetric, a
#'   diagonal of exactly 1), `is_positive_definite` and `defect`: `NA` when
#'   the matrix is positive definite, else the first of three reasons that
#'   applies, in words. A class with two or more members has a within-class
#'   correlation of 1; a within-class correlation is at or below
#'   `-1 / (n - 1)` for its class of `n` members; or the correlations between
#'   classes are too strong for those within them, or for one another (the
#'   reduced matrix is not positive definite).
#' @export
#' @examples
#' classes <- matrix(c(1, 0.3,
#'                     0.3, 1), 2, byrow = TRUE,
#'                   dimnames = list(c("a", "b"), c("a", "b")))
#' expanded <- expand_correlation(classes, c(1, 1, 2), 0.5)
#' expanded$matrix
#' expanded$is_positive_definite
#' gaussian_copula(expanded$matrix)
#' # The classes by name, and one value of within per class.
#' expand_correlation(classes, c(x = "a", y = "b", z = "a"), c(0.5, 0.2))$matrix
#' # 0.1 within a class cannot go with 0.9 between the classes: the matrix
#' # is returned all the same, and can be repaired.
#' bad <- expand_correlation(matrix(c(1, 0.9, 0.9, 1), 2), c(1, 1, 2, 2), 0.1)
#' bad$defect
#' gaussian_copula(nearest_correlation(bad$matrix)$matrix)
expand_correlation <- function(classes, class_of, within) {
  a <- as.matrix(classes)
  if (nrow(a) != ncol(a)) stop("classes must be square", call. = FALSE)
  k <- nrow(a)
  # The names of the classes, asked for only where names are matched
  # against them: a matrix without them, or with names that disagree, is
  # accepted when the classes are given by index and position.
  class_names <- function(when) {
    labels <- rownames(a)
    if (is.null(labels)) {
      labels <- colnames(a)
    } else if (!is.null(colnames(a)) && !identical(labels, colnames(a))) {
      stop("the row names and the column names of classes must agree", call. = FALSE)
    }
    if (is.null(labels)) {
      stop(sprintf("classes must have dimension names when %s", when), call. = FALSE)
    }
    if (anyDuplicated(labels)) {
      stop("the dimension names of classes must be unique", call. = FALSE)
    }
    labels
  }
  if (is.factor(class_of) || is.character(class_of)) {
    labels <- class_names("class_of is a factor or a character vector")
    # By label: the levels of a factor need not be in the matrix's order.
    index <- match(as.character(class_of), labels)
    if (anyNA(index)) {
      stop(sprintf("class_of names a class that classes does not have: %s",
                   as.character(class_of)[is.na(index)][1]), call. = FALSE)
    }
  } else if (is.numeric(class_of)) {
    index <- as.double(class_of)
    if (anyNA(index) || any(index != floor(index)) || any(index < 1) || any(index > k)) {
      stop("class_of must hold whole class indices from 1 to the number of classes",
           call. = FALSE)
    }
  } else {
    stop("class_of must be a numeric vector, a factor or a character vector", call. = FALSE)
  }
  w <- as.double(within)
  if (length(w) == 1L) {
    w <- rep(w, k)
  } else if (!is.null(names(within)) && length(w) == k) {
    # By name, as class_of: the names of within need not be in the matrix's
    # order, and dropping them would put the values on the wrong classes.
    # Unique class names, each found among as many names, are all of them.
    labels <- class_names("within has names")
    position <- match(labels, names(within))
    if (anyNA(position)) {
      stop(sprintf("within has names, and none of them is the class: %s",
                   labels[is.na(position)][1]), call. = FALSE)
    }
    w <- w[position]
  }
  # Row by row, as the Rust function reads it; a matrix that is not
  # symmetric is refused there.
  expanded <- rust_result(expand_correlation_rust(as.double(t(a)), as.double(k), index - 1, w))
  n <- length(index)
  members <- names(class_of)
  expanded$matrix <- array(expanded$matrix, c(n, n),
                           if (!is.null(members)) list(members, members))
  expanded
}

#' Vine copulas
#'
#' A C- or D-vine copula built from bivariate pair copulas (Aas et al.
#' 2009). `pair_copula()` is one: a family, its parameter and a rotation by
#' 0, 90, 180 or 270 degrees (for Clayton, Gumbel and Joe; 90 and 270 give
#' negative dependence; pyvinecopulib's conventions). In a C-vine, tree `t`
#' joins the `t`-th variable in the order to every later one, given those
#' before; in a D-vine, variables `t` places apart in the order, given those
#' between. Each edge's first argument is its earlier variable. Fewer trees
#' than `d - 1` truncate the vine (the rest independence).
#' `copula_log_density()` is the vine's log-density.
#'
#' @param family One of `"independence"`, `"gaussian"`, `"student"`,
#'   `"clayton"`, `"gumbel"`, `"frank"` and `"joe"`.
#' @param parameter Gaussian and Student t correlation in (-1, 1); Clayton
#'   above 0; Gumbel and Joe at least 1; Frank not 0.
#' @param rotation 0, 90, 180 or 270 (0 for the Student t).
#' @param nu The Student t's degrees of freedom; `NULL` for the others.
#' @param kind `"c"` or `"d"`.
#' @param order The dimensions (1, 2, ...) in vine order.
#' @param pairs A list of trees, tree `t` a list of its `d - t` pair copulas.
#' @param copula A vine [copula].
#' @param u A point or a matrix with one point per row.
#' @returns `pair_copula()`: a list; `vine_copula()`: a [copula];
#'   `copula_log_density()`: one value per point.
#' @export
#' @examples
#' v <- vine_copula("d", 1:3, list(
#'   list(pair_copula("gumbel", 2), pair_copula("clayton", 1.5, 90)),
#'   list(pair_copula("frank", 3))))
#' copula_log_density(v, c(0.2, 0.7, 0.4))
#' copula_sample(v, 3, seed = 1)
vine_copula <- function(kind = c("c", "d"), order, pairs) {
  kind <- match.arg(kind)
  copula(rust_result(RiskCopula$vine(kind, as.double(order), pairs)))
}

#' @rdname vine_copula
#' @export
pair_copula <- function(family = c("independence", "gaussian", "student", "clayton", "gumbel",
                                   "frank", "joe"),
                        parameter = 0, rotation = 0, nu = NULL) {
  family <- match.arg(family)
  list(family, as.double(parameter), as.double(rotation), if (is.null(nu)) NA_real_ else as.double(nu))
}

#' Fit a pair copula
#'
#' `fit_pair_copula()` is the maximum likelihood fit of one family in one
#' rotation to observations `(u, v)` in `(0, 1)` (take [pseudo_obs()] of raw
#' data first), within pyvinecopulib's parameter bounds; the Student t by
#' its profile likelihood over `nu` in `[2, 50]`. `select_pair_copula()`
#' picks the best by AIC or BIC over `families` (each of Clayton, Gumbel and
#' Joe in the two rotations that match the sign of Kendall's tau) and
#' independence, as pyvinecopulib's `Bicop.select` does; with
#' `independence_test` a level, a pair whose Kendall test p-value is above
#' it is independence. `kendall_tau()` is Kendall's tau-b and `pseudo_obs()`
#' each value's average rank over `n + 1`.
#'
#' @param u,v Observations in `(0, 1)`.
#' @param family A family, as for [pair_copula()].
#' @param rotation 0, 90, 180 or 270.
#' @param families Families to try; `NULL` for the Gaussian, Student,
#'   Clayton, Gumbel, Frank and Joe.
#' @param criterion `"aic"` or `"bic"`.
#' @param independence_test A level for the independence test, or `NULL`.
#' @param x,y Samples.
#' @returns `fit_pair_copula()` and `select_pair_copula()`: a list with
#'   `pair` (a [pair_copula()]), `log_likelihood`, `n_parameters`, `aic` and
#'   `bic`; `kendall_tau()` a number; `pseudo_obs()` a vector.
#' @export
#' @examples
#' set.seed(1)
#' x <- rnorm(500)
#' y <- x + rnorm(500)
#' u <- pseudo_obs(x)
#' v <- pseudo_obs(y)
#' kendall_tau(x, y)
#' select_pair_copula(u, v)$pair
fit_pair_copula <- function(u, v, family, rotation = 0) {
  pair_fit_result(rust_result(pair_fit_rust(as.double(u), as.double(v), as.character(family),
                                            as.double(rotation))))
}

#' @rdname fit_pair_copula
#' @export
select_pair_copula <- function(u, v, families = NULL, criterion = c("aic", "bic"),
                               independence_test = NULL) {
  criterion <- match.arg(criterion)
  pair_fit_result(rust_result(pair_select_rust(
    as.double(u), as.double(v), if (is.null(families)) character() else as.character(families),
    criterion, if (is.null(independence_test)) NaN else as.double(independence_test)
  )))
}

#' @rdname fit_pair_copula
#' @export
kendall_tau <- function(x, y) rust_result(kendall_tau_rust(as.double(x), as.double(y)))

#' @rdname fit_pair_copula
#' @export
pseudo_obs <- function(x) rust_result(pseudo_observations_rust(as.double(x)))

pair_fit_result <- function(r) {
  list(pair = list(r$family, r$parameter, r$rotation, r$nu), log_likelihood = r$log_likelihood,
       n_parameters = r$n_parameters, aic = r$aic, bic = r$bic)
}

#' R-vine copulas
#'
#' `rvine_copula()` is a regular vine copula given by its R-vine matrix in
#' vinecopulib's convention (rvinecopulib's `rvine_matrix`, pyvinecopulib's
#' `Vinecop.matrix`): `d x d`, the order on the antidiagonal
#' `M[d - j + 1, j]`, and above it in column `j` row `t` the variable that
#' tree `t`'s edge `j` joins to it, given the variables above it in the
#' column; 0 below the antidiagonal and in the rows of trees not kept. R's
#' VineCopula package stores the same vine flipped upside down and left to
#' right. `rvine_structure()` gives a vine's matrix and pair copulas, a C-
#' or D-vine's as an R-vine. [copula_log_density()] and [copula_sample()]
#' take an R-vine.
#'
#' @param matrix The R-vine matrix.
#' @param pairs A list of trees, tree `t` a list of its `d - t` pair
#'   copulas ([pair_copula()]) by column, each with first argument the
#'   column's antidiagonal variable. Fewer trees truncate the vine.
#' @param copula A vine [copula].
#' @returns `rvine_copula()`: a [copula]; `rvine_structure()`: a list with
#'   `matrix` and `pairs`.
#' @export
#' @examples
#' g <- pair_copula("gaussian", 0.5)
#' m <- matrix(c(2, 3, 1, 3, 2, 0, 3, 0, 0), 3)
#' v <- rvine_copula(m, list(list(g, g), list(g)))
#' copula_log_density(v, c(0.2, 0.7, 0.4))
#' rvine_structure(vine_copula("d", 1:3, list(list(g, g), list(g))))$matrix
rvine_copula <- function(matrix, pairs) {
  copula(rust_result(RiskCopula$rvine(as.double(as.matrix(matrix)), pairs)))
}

#' @rdname rvine_copula
#' @export
rvine_structure <- function(copula) {
  r <- rust_result(copula@ptr$rvine_structure())
  d <- round(sqrt(length(r$matrix)))
  list(matrix = matrix(as.integer(r$matrix), d), pairs = r$pairs)
}

#' Fit a vine copula
#'
#' A vine fitted to `data` tree by tree, each edge's pair copula chosen as
#' [select_pair_copula()] chooses on the conditional values the trees below
#' give at their estimates (sequential maximum likelihood). On a given R-vine
#' `matrix` this is rvinecopulib's `vinecop(data, structure = matrix)`;
#' without one the structure is chosen by Dissmann's algorithm, as
#' `vinecop(data)`: each tree the spanning tree of largest total `|tau|`
#' over the edges the proximity condition allows.
#'
#' @param data A matrix with one row an observation and one column a
#'   variable, values in `(0, 1)` (take [pseudo_obs()] of each column of raw
#'   data first).
#' @param matrix An R-vine matrix as for [rvine_copula()], or `NULL` to
#'   select the structure.
#' @inheritParams fit_pair_copula
#' @param trunc_level The number of trees to fit, or `NULL` for all.
#' @returns A list with `copula` (an R-vine [copula]), `matrix`, `pairs`,
#'   `log_likelihood`, `n_parameters`, `aic` and `bic`.
#' @export
#' @examples
#' u <- copula_sample(gaussian_copula(matrix(c(1, 0.7, 0.5, 0.7, 1, 0.3, 0.5, 0.3, 1), 3)),
#'                    1000, seed = 1)
#' fit <- fit_vine_copula(u)
#' fit$matrix
#' fit$aic
fit_vine_copula <- function(data, matrix = NULL, families = NULL, criterion = c("aic", "bic"),
                            independence_test = NULL, trunc_level = NULL) {
  criterion <- match.arg(criterion)
  data <- as.matrix(data)
  r <- rust_result(vine_fit_rust(
    as.double(data), as.double(nrow(data)),
    if (is.null(matrix)) double() else as.double(as.matrix(matrix)),
    if (is.null(families)) character() else as.character(families), criterion,
    if (is.null(independence_test)) NaN else as.double(independence_test),
    if (is.null(trunc_level)) NaN else as.double(trunc_level)
  ))
  d <- ncol(data)
  m <- base::matrix(as.integer(r$matrix), d)
  list(copula = rvine_copula(m, r$pairs), matrix = m, pairs = r$pairs,
       log_likelihood = r$log_likelihood, n_parameters = r$n_parameters, aic = r$aic, bic = r$bic)
}

#' @rdname vine_copula
#' @export
copula_log_density <- function(copula, u) {
  u <- if (is.matrix(u)) u else matrix(u, nrow = 1)
  rust_result(copula@ptr$log_density(as.double(u), as.double(nrow(u))))
}

#' Copula distribution function
#'
#' `C(u) = P(U_1 <= u_1, ..., U_d <= u_d)` at each point: the Gaussian
#' copula's exactly in two dimensions (the bivariate normal cdf by Genz's
#' method, about `1e-15`) and in more by Genz's quasi-Monte Carlo method
#' within an absolute error of about `1e-5` ([mvn_cdf()];
#' [copula_cdf_estimate()] for the settings and the error), the
#' Archimedean copulas' in any. The t copula has none yet and is an error.
#'
#' @param copula A [copula].
#' @param u A point (a vector of `copula@dimension` values in `[0, 1]`) or a
#'   matrix with one point per row.
#' @returns The distribution function at each point.
#' @export
#' @examples
#' copula_cdf(gaussian_copula(matrix(c(1, 0.5, 0.5, 1), 2)), c(0.5, 0.5))
#' copula_cdf(archimedean_copula("gumbel", 2), rbind(c(0.2, 0.3), c(0.9, 0.9)))
copula_cdf <- function(copula, u) {
  u <- if (is.matrix(u)) u else matrix(u, nrow = 1)
  rust_result(copula@ptr$cdf(as.double(u), as.double(nrow(u))))
}

#' Gaussian copula cdf with its error estimate
#'
#' The Gaussian copula's distribution function at each point with Genz's
#' error estimate ([mvn_cdf()]): exact in two dimensions, and wherever at
#' most two coordinates are below 1.
#'
#' @param copula A [gaussian_copula()].
#' @param u A point or a matrix with one point per row.
#' @param abs_tol Absolute error to reach, three standard errors.
#' @param max_points Most integrand evaluations.
#' @param seed Seed of the scrambles, so a call is reproducible.
#' @returns A data frame with `value`, `error`, `points` and `converged`,
#'   one row per point.
#' @export
#' @examples
#' r <- matrix(0.5, 3, 3)
#' diag(r) <- 1
#' copula_cdf_estimate(gaussian_copula(r), c(0.5, 0.5, 0.5), abs_tol = 1e-7)
copula_cdf_estimate <- function(copula, u, abs_tol = 1e-5, max_points = 2^22, seed = 0) {
  u <- if (is.matrix(u)) u else matrix(u, nrow = 1)
  n <- nrow(u)
  e <- rust_result(copula@ptr$cdf_estimate(
    as.double(u), as.double(n), as.double(abs_tol), as.double(max_points), as.double(seed)
  ))
  data.frame(value = e[seq_len(n)], error = e[n + seq_len(n)],
             points = e[2 * n + seq_len(n)], converged = e[3 * n + seq_len(n)] == 1)
}

#' Gaussian copula draws on Sobol points
#'
#' `n` draws on scrambled Sobol points ([sobol_points()]), quasi-Monte
#' Carlo: each point `w` becomes `pnorm(L qnorm(w))`. Over a power of two of
#' points each margin is spread far more evenly than random draws, so a
#' statistic converges faster; the rows are not independent, so a standard
#' error needs several seeds. At most 1,111 dimensions.
#'
#' @param copula A [gaussian_copula()].
#' @param n Number of draws; a power of two keeps them balanced.
#' @param seed Seed of the scramble.
#' @returns An `n` by `copula@dimension` matrix of uniforms in `(0, 1)`.
#' @export
#' @examples
#' u <- copula_sample_qmc(gaussian_copula(matrix(c(1, 0.6, 0.6, 1), 2)), 1024, seed = 7)
#' all(sort(floor(u[, 1] * 1024)) == 0:1023)
copula_sample_qmc <- function(copula, n, seed = 0) {
  m <- rust_result(copula@ptr$sample_qmc(as.double(n), as.double(seed)))
  matrix(m, nrow = n)
}

#' Multivariate normal probability
#'
#' `P(lower < X < upper)` for `X ~ N(0, R)` by Genz's method: exact in one
#' and two dimensions; in more, Genz's integral after a Cholesky separation
#' of the variables (reordered as Genz and Bretz do), estimated by
#' `scrambles` independently scrambled Sobol sequences, the points doubled
#' until three standard errors are at most `abs_tol` or the points reach
#' `max_points`. The method of `mvtnorm::pmvnorm()`, with Sobol points in
#' place of its lattice rules, so results agree within the errors.
#'
#' @param upper Upper limits (`Inf` for none).
#' @param correlation A positive definite correlation or covariance matrix.
#' @param lower Lower limits; `NULL` for `-Inf`.
#' @param abs_tol Absolute error to reach, three standard errors; with ten
#'   scrambles the true error exceeds it in about 1.5% of calls.
#' @param max_points Most integrand evaluations.
#' @param scrambles Independent scrambles, at least 2.
#' @param seed Seed of the scrambles, so a call is reproducible.
#' @returns The probability, with attributes `error`, `points` and
#'   `converged`.
#' @export
#' @examples
#' r <- matrix(0.5, 3, 3)
#' diag(r) <- 1
#' mvn_cdf(c(0, 0, 0), r) # 1/4
mvn_cdf <- function(upper, correlation, lower = NULL, abs_tol = 1e-5, max_points = 2^22,
                    scrambles = 10, seed = 0) {
  upper <- as.double(upper)
  lower <- if (is.null(lower)) rep(-Inf, length(upper)) else as.double(lower)
  e <- rust_result(mvn_cdf_rust(lower, upper, as.double(correlation), as.double(abs_tol),
                                as.double(max_points), as.double(scrambles), as.double(seed)))
  structure(e[1], error = e[2], points = e[3], converged = e[4] == 1)
}

#' Tail statistics of weighted draws
#'
#' The estimators of an importance sample ([simulate_events_weighted()]):
#' the self-normalised mean `sum(w * x) / sum(w)`, and the VaR and TVaR of
#' the distribution putting mass `w_i / sum(w)` on draw `i`, each with a
#' standard error by batch means (the draws split, in order, into
#' `batches` runs, each estimated alone). Equal weights give the plain
#' estimators.
#'
#' @param values The draws.
#' @param weights One a draw, non-negative, with a positive sum.
#' @param p Probability levels.
#' @param batches Number of batches for the standard errors.
#' @returns A data frame with a row a level: `p`, `var`, `var_se`, `tvar`
#'   and `tvar_se`; attributes `mean`, `mean_se`, `mean_weight` and
#'   `effective_sample_size` (`sum(w)^2 / sum(w^2)`).
#' @export
#' @examples
#' weighted_tail(c(1, 2, 3), c(1, 1, 2), 0.5, batches = 3)
weighted_tail <- function(values, weights, p, batches = 20) {
  r <- rust_result(weighted_tail_rust(as.double(values), as.double(weights), as.double(p),
                                      as.double(batches)))
  structure(data.frame(p = r$p, var = r$var, var_se = r$var_se, tvar = r$tvar, tvar_se = r$tvar_se),
            mean = r$mean, mean_se = r$mean_se, mean_weight = r$mean_weight,
            effective_sample_size = r$effective_sample_size)
}

#' Sobol points
#'
#' `n` points of the Sobol sequence in `dim` dimensions: Joe and Kuo's
#' direction numbers (up to 1,111 dimensions) at 32 bits, in Gray-code
#' order. Unscrambled, the points are SciPy's
#' `stats.qmc.Sobol(dim, scramble=False, bits=32)` exactly, the first at the
#' origin. Scrambled, a linear matrix scramble with a digital shift drawn
#' from `seed` (SciPy's kind of scramble, not its random stream) makes each
#' point uniform and keeps the balance: over `2^m` points each `1 / 2^m` of
#' a coordinate holds one point.
#'
#' @param n Number of points.
#' @param dim Number of dimensions.
#' @param scramble Whether to scramble.
#' @param seed Seed of the scramble.
#' @returns An `n` by `dim` matrix.
#' @export
#' @examples
#' sobol_points(4, 2, scramble = FALSE)
sobol_points <- function(n, dim, scramble = TRUE, seed = 0) {
  m <- rust_result(sobol_rust(as.double(n), as.double(dim), isTRUE(scramble), as.double(seed)))
  matrix(m, nrow = n)
}

#' Draw uniforms from a copula
#'
#' Row `i` uses stream `i - 1` of `seed`, so any row replays alone.
#'
#' @param copula A [copula].
#' @param n Number of draws.
#' @param seed Seed, a whole number.
#' @returns An `n` by `copula@dimension` matrix of uniforms in `(0, 1)`.
#' @export
#' @examples
#' copula_sample(archimedean_copula("gumbel", 2), 5, seed = 1)
copula_sample <- function(copula, n, seed) {
  u <- rust_result(copula@ptr$sample(as.double(n), as.double(seed)))
  matrix(u, nrow = n)
}

#' Simulate marginals joined by a copula
#'
#' In simulation `i`, draws uniforms from `copula` and applies each
#' marginal's quantile function.
#'
#' @param copula A [copula].
#' @param marginals A list of [lognormal] or [grid_distribution] objects,
#'   one per copula dimension.
#' @param n_sims Number of simulations.
#' @param seed Seed, a whole number.
#' @param keys A data frame with one row per marginal and one column per
#'   dimension; defaults to `data.frame(component = seq_along(marginals))`.
#' @returns A [predictive_distribution].
#' @export
#' @examples
#' pd <- copula_simulate(
#'   gaussian_copula(matrix(c(1, 0.4, 0.4, 1), 2)),
#'   list(lognormal_from_mean_cv(100, 0.2), lognormal_from_mean_cv(50, 1)),
#'   n_sims = 10000, seed = 42,
#'   keys = data.frame(lob = c("motor", "property"))
#' )
#' mean(pd)
copula_simulate <- function(copula, marginals, n_sims, seed, keys = NULL) {
  if (is.null(keys)) keys <- data.frame(component = seq_along(marginals))
  keys <- as.data.frame(keys, stringsAsFactors = FALSE)
  ptrs <- lapply(marginals, function(m) m@ptr)
  predictive_distribution(ptr = rust_result(copula@ptr$simulate(
    ptrs, as.double(n_sims), as.double(seed), names(keys), as.list(keys)
  )))
}

#' Reorder draws to a target correlation (Iman-Conover)
#'
#' Every component keeps exactly its own draws; only their pairing across
#' simulations changes. The correlation of the result's normal scores is
#' close to `correlation`, and Spearman's rho close to
#' `(6 / pi) * asin(correlation / 2)`.
#'
#' @param x A [predictive_distribution].
#' @param correlation A correlation matrix with one row and column per
#'   component.
#' @param seed Seed for shuffling the scores, a whole number.
#' @param dof Student t reference scores with these degrees of freedom,
#'   which give more joint extremes than the default normal scores (CAS
#'   Monograph 15, section 8.2.3; `aggregate`'s `dof`).
#' @param scores Reference scores of your own, one per simulation, in any
#'   order. Give `dof` or `scores`, not both.
#' @param shuffle_rows Shuffle the result's rows. Without it the first
#'   component comes back sorted ascending, which matters to anything that
#'   reads the rows in order or a slice of them; whole-sample statistics do
#'   not notice.
#' @returns A [predictive_distribution] with the same keys and marginals.
#' @export
#' @examples
#' pd <- predictive_distribution(
#'   cbind(1:1000, (1:1000 * 7919) %% 1000),
#'   data.frame(lob = c("a", "b"))
#' )
#' joined <- iman_conover(pd, matrix(c(1, 0.7, 0.7, 1), 2), seed = 3)
#' cor(draw_matrix(joined), method = "spearman")
iman_conover <- function(x, correlation, seed, dof = NULL, scores = NULL, shuffle_rows = FALSE) {
  correlation <- as.matrix(correlation)
  predictive_distribution(ptr = rust_result(
    iman_conover_reorder(x@ptr, as.double(correlation), as.double(seed),
                         if (is.null(dof)) NaN else as.double(dof),
                         if (is.null(scores)) double() else as.double(scores),
                         isTRUE(shuffle_rows))
  ))
}

#' Generalized Pareto fit
#'
#' Maximum likelihood fit of the generalized Pareto distribution
#' `P(X > x) = (1 + xi * x / beta)^(-1 / xi)` to exceedances (values over a
#' threshold, minus the threshold), as `evd::fpot` or SciPy's
#' `genpareto.fit(floc = 0)`.
#'
#' @param exceedances At least 3 non-negative values, not all equal.
#' @returns A named numeric vector `c(xi = , beta = )`.
#' @export
#' @examples
#' y <- 2 * expm1(0.5 * -log1p(-ppoints(1000))) / 0.5 # GPD(0.5, 2) quantiles
#' gpd_fit(y)
gpd_fit <- function(exceedances) {
  stats::setNames(rust_result(gpd_mle(as.double(exceedances))), c("xi", "beta"))
}

#' Peaks-over-threshold tail
#'
#' Fits a generalized Pareto distribution to the draws above their empirical
#' `level` quantile, so that [VaR()] and [TVaR()] at levels above `level`
#' extend smoothly past the largest draw.
#'
#' @param draws A [sampled] object.
#' @param level Threshold level, for example `0.95` for the top 5%.
#' @returns A `pot_tail` object with `threshold`, `p_exceed`, `xi` and `beta`
#'   properties; [VaR()] and [TVaR()] accept levels `p >= 1 - p_exceed`.
#' @export
#' @examples
#' s <- sampled(qlnorm(ppoints(100000)))
#' tail <- pot_tail(s, 0.95)
#' VaR(tail, 0.999) / qlnorm(0.999)
#' TVaR(tail, c(0.99, 0.999))
pot_tail <- S7::new_class(
  "pot_tail",
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("EvtTail"),
    threshold = S7::new_property(S7::class_double, getter = function(self) self@ptr$threshold()),
    p_exceed = S7::new_property(S7::class_double, getter = function(self) self@ptr$p_exceed()),
    xi = S7::new_property(S7::class_double, getter = function(self) self@ptr$xi()),
    beta = S7::new_property(S7::class_double, getter = function(self) self@ptr$beta())
  ),
  constructor = function(draws, level) {
    S7::new_object(S7::S7_object(), ptr = rust_result(EvtTail$fit(draws@ptr, as.double(level))))
  }
)

S7::method(VaR, pot_tail) <- function(dist, p, ...) rust_result(dist@ptr$var(as.double(p)), S7::S7_generic_call())
S7::method(TVaR, pot_tail) <- function(dist, p, ...) rust_result(dist@ptr$tvar(as.double(p)), S7::S7_generic_call())
S7::method(print, pot_tail) <- function(x, ...) {
  cat(sprintf("<pot_tail> threshold %s (top %s), GPD xi = %s, beta = %s\n",
              format(x@threshold), format(x@p_exceed), format(x@xi), format(x@beta)))
  invisible(x)
}

#' Capital allocation and diversification
#'
#' Splits the distortion risk measure of a portfolio's total, `rho(S)`, back
#' to its components, and reports each component's stand-alone measure.
#'
#' | `method` | Allocation to component `j` |
#' |---|---|
#' | `"euler"` | co-measure, as [allocate()] (CoTVaR for TVaR) |
#' | `"covariance"` | `rho(S) Cov(X_j, S) / Var(S)`; spreads the mean by covariance too |
#' | `"covariance_margin"` | `E[X_j] + (rho(S) - E[S]) Cov(X_j, S) / Var(S)`: the mean plus a share of the margin (Kalkbrener; *Pricing Insurance Risk*, Exercise 217) |
#' | `"proportional"` | stand-alone measures scaled to `rho(S)` |
#' | `"marginal"` | `rho(S) - rho(S - X_j)` (Merton-Perold); does not add up |
#' | `"shapley"` | Shapley value of `v(T) = rho(sum of T)`; at most 12 components |
#'
#' Euler is the only method consistent with marginal changes to the
#' portfolio. The components must add up to the portfolio being allocated.
#'
#' @param x A [predictive_distribution].
#' @param distortion A [distortion].
#' @param method One of `"euler"`, `"covariance"`, `"covariance_margin"`,
#'   `"proportional"`, `"marginal"`, `"shapley"`.
#' @returns A list with `total` (`rho(S)`), `diversification_benefit`
#'   (`sum(standalone) - total`) and `by_component`, the `keys` data frame of
#'   `x` with columns `standalone`, `allocated` and `diversification`
#'   (`standalone - allocated`).
#' @export
#' @examples
#' pd <- predictive_distribution(
#'   matrix(c(1, 4, 2, 3, 2, 1, 5, 6), ncol = 2),
#'   data.frame(lob = c("motor", "property"))
#' )
#' a <- capital_allocation(pd, distortion("tvar", 0.5), "shapley")
#' a$by_component
#' a$diversification_benefit
capital_allocation <- function(x, distortion,
                               method = c("euler", "covariance", "covariance_margin", "proportional",
                                          "marginal", "shapley")) {
  method <- match.arg(option_alias(method, c("natural" = "euler")),
                      c("euler", "covariance", "covariance_margin", "proportional", "marginal",
                        "shapley"))
  allocation_result(x, rust_result(distortion@ptr$capital(x@ptr, method)))
}

#' Shapley allocation of any cost
#'
#' The Shapley value of the game whose cost is `cost` of each sub-portfolio,
#' for any cost function, not only a distortion: a standard deviation
#' premium, a variance, an expected utility. `cost` is called with the
#' sub-portfolio's total in each simulation, in simulation order, once for
#' each of the `2^m - 1` non-empty sub-portfolios (the empty one costs 0).
#'
#' @param x A [predictive_distribution] with at most 12 components.
#' @param cost A function of a numeric vector of draws returning a number.
#' @returns As [capital_allocation()]: `total` (`cost` of the portfolio),
#'   `diversification_benefit` and `by_component` with `standalone`,
#'   `allocated` (the Shapley values, summing to `total`) and
#'   `diversification`.
#' @export
#' @examples
#' pd <- predictive_distribution(
#'   matrix(c(1, 4, 2, 3, 2, 1, 5, 6), ncol = 2),
#'   data.frame(lob = c("motor", "property"))
#' )
#' sd_premium <- function(x) mean(x) + sqrt(mean((x - mean(x))^2))
#' shapley_allocation(pd, sd_premium)$by_component
shapley_allocation <- function(x, cost) {
  stopifnot(is.function(cost))
  allocation_result(x, rust_result(shapley_rust(x@ptr, cost)))
}

#' Haircut and equal risk allocations
#'
#' Allocate an exogenous `total` (a premium, a capital amount) by each
#' component's stand-alone measure at one level (*Pricing Insurance Risk*,
#' sections 12.2.3 and 12.2.4). `haircut_allocation()` takes the level and
#' scales the stand-alone measures to `total`; `equal_risk_allocation()` finds
#' the one level at which they add up to `total` (for VaR and TVaR, the
#' components priced as if comonotonic; for EPD, the same EPD ratio for
#' each). A VaR of draws moves in steps: where no level adds up exactly, the
#' level is the lowest that reaches `total` and its VaRs are scaled to it.
#'
#' @param x A [predictive_distribution].
#' @param total The amount to allocate.
#' @param measure `"var"`, `"tvar"` (`level` a probability) or `"epd"`
#'   (`level` the EPD ratio `r`: the assets at which `E[(X - a)+] = r E[X]`).
#' @param level The level of the stand-alone measures.
#' @returns A list with `level`, `total` and `by_component`, the `keys` data
#'   frame of `x` with columns `standalone` (the measure at `level`) and
#'   `allocated` (summing to `total`).
#' @export
#' @examples
#' pd <- predictive_distribution(
#'   matrix(c(1, 4, 2, 3, 2, 1, 5, 6), ncol = 2),
#'   data.frame(lob = c("motor", "property"))
#' )
#' haircut_allocation(pd, 18, "tvar", 0.5)$by_component
#' equal_risk_allocation(pd, 9, "tvar")$level
haircut_allocation <- function(x, total, measure = c("tvar", "var", "epd"), level) {
  measure <- match.arg(measure)
  level_result(x, rust_result(haircut_rust(x@ptr, as.double(total), measure, as.double(level))))
}

#' @rdname haircut_allocation
#' @export
equal_risk_allocation <- function(x, total, measure = c("tvar", "var", "epd")) {
  measure <- match.arg(measure)
  level_result(x, rust_result(equal_risk_rust(x@ptr, as.double(total), measure)))
}

level_result <- function(x, r) {
  out <- x@keys
  out$standalone <- r$standalone
  out$allocated <- r$allocated
  list(level = r$level, total = r$total, by_component = out)
}

allocation_result <- function(x, r) {
  out <- x@keys
  out$standalone <- r$standalone
  out$allocated <- r$allocated
  out$diversification <- r$standalone - r$allocated
  list(
    total = r$total,
    diversification_benefit = sum(r$standalone) - r$total,
    by_component = out
  )
}

#' The Rearrangement Algorithm and the worst VaR of a sum
#'
#' `rearrange()` is Puccetti and Rueschendorf's algorithm: it orders each
#' column of `x` opposite to the sum of the others until the smallest row sum
#' stops rising by `tolerance`. `worst_var()` applies it to `n` quantiles of
#' each marginal from `p` up (Embrechts, Puccetti and Rueschendorf's lower
#' matrix) to estimate the worst VaR at `p` of their sum under unknown
#' dependence (*Pricing Insurance Risk*, Exercise 59). It is a heuristic
#' whose answer depends on the start: as given, column `j` rotated down by
#' `rotate * j` places, or each column shuffled from `seed`.
#'
#' @param x A numeric matrix, one column per variable.
#' @param marginals A list of severities.
#' @param p The VaR level.
#' @param n Quantiles per marginal.
#' @param rotate,seed The start; at most one.
#' @param tolerance The rise in the smallest row sum below which it stops.
#' @returns A list with `value` (the smallest row sum, the worst VaR
#'   estimate), `columns` (the final arrangement as a matrix) and
#'   `iterations`.
#' @export
#' @examples
#' rearrange(cbind(1:4, 1:4))$value
#' m <- lapply(c(1, 2, 3), function(cv) lognormal_from_mean_cv(10, cv))
#' worst_var(m, 0.99, n = 40, rotate = 19)$value
rearrange <- function(x, rotate = NULL, seed = NULL, tolerance = 1e-6) {
  x <- as.matrix(x)
  r <- rust_result(rearrange_rust(as.double(x), as.double(ncol(x)),
                                  if (is.null(rotate)) NaN else as.double(rotate),
                                  if (is.null(seed)) NaN else as.double(seed), as.double(tolerance)))
  list(value = r$value, columns = matrix(r$columns, ncol = ncol(x)), iterations = r$iterations)
}

#' @rdname rearrange
#' @export
worst_var <- function(marginals, p, n = 100, rotate = NULL, seed = NULL, tolerance = 1e-6) {
  # The core's worst_var, with its checks on p and n (#838).
  if (!is.list(marginals) || !length(marginals)) {
    stop("marginals must be a non-empty list of distributions", call. = FALSE)
  }
  r <- rust_result(worst_var_rust(lapply(marginals, function(m) m@ptr), as.double(p),
                                  as.double(n), if (is.null(rotate)) NaN else as.double(rotate),
                                  if (is.null(seed)) NaN else as.double(seed), as.double(tolerance)))
  list(value = r$value, columns = matrix(r$columns, ncol = length(marginals)),
       iterations = r$iterations)
}

#' Tail diagnostics
#'
#' `mean_excess()` is the empirical mean-excess function
#' `e(u) = E[X - u | X > u]` at each threshold (linear above a threshold where
#' a generalized Pareto fits); `hill_estimator()` gives Hill estimates of the
#' tail index `xi` (`1 / alpha`) from the `k` largest values. Both help
#' choose a threshold for [pot_tail()].
#'
#' @param x Numeric vector of losses or draws.
#' @param thresholds Thresholds.
#' @param k Numbers of top values to use.
#' @returns `mean_excess()`: a data frame with `threshold`, `mean_excess`
#'   (`NaN` where no value exceeds it) and `n_above`. `hill_estimator()`: a
#'   numeric vector, one estimate per `k`.
#' @name tail_diagnostics
#' @examples
#' mean_excess(c(1, 2, 3, 4), 2)
#' x <- (1 - (seq_len(2000) - 0.5) / 2000)^-0.5
#' hill_estimator(x, c(100, 200))
NULL

#' @rdname tail_diagnostics
#' @export
mean_excess <- function(x, thresholds) {
  as.data.frame(mean_excess_rust(as.double(x), as.double(thresholds)))
}

#' @rdname tail_diagnostics
#' @export
hill_estimator <- function(x, k) rust_result(hill_rust(as.double(x), as.double(k)))

#' Threshold diagnostics for peaks over threshold
#'
#' At each threshold, the mean excess and the generalized Pareto fitted to
#' the exceedances, with standard errors: the numbers behind the mean
#' residual life plot and the parameter stability plots of
#' `ismev::mrl.plot()` and `ismev::gpd.fitrange()`. Above a threshold where
#' a GPD fits, the mean excess is linear in the threshold and the shape `xi`
#' and modified scale `beta - xi * u` are constant up to their sampling
#' error: pick the lowest threshold above which they are stable, then fit
#' [pot_tail()] there. Standard errors come from the observed information
#' and hold for `xi > -0.5`.
#'
#' @param x Numeric vector of losses or draws.
#' @param thresholds Thresholds.
#' @returns A data frame with one row per threshold: `threshold`, `n_above`,
#'   `mean_excess`, `mean_excess_se` (the standard deviation of the
#'   exceedances over `sqrt(n_above)`), `xi`, `xi_se`, `beta`,
#'   `modified_scale` and `modified_scale_se`. Fields that cannot be
#'   estimated (fewer than 2 values above for the standard error of the mean
#'   excess, 3 for the GPD) are `NaN`.
#' @seealso [mean_excess()], [hill_estimator()], [pot_tail()]
#' @export
#' @examples
#' p <- (seq_len(2000) - 0.5) / 2000
#' x <- ((1 - p)^(-1 / 2) - 1)^(1 / 1.5) # a Burr: xi tends to 1/3
#' threshold_diagnostics(x, c(0.5, 1, 2))
threshold_diagnostics <- function(x, thresholds) {
  as.data.frame(threshold_diagnostics_rust(as.double(x), as.double(thresholds)))
}
