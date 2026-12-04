#' @include logistic_credibility.R
NULL

#' Logistic credibility with temporal decay: the Bayesian fit
#'
#' Samples the posterior of the logistic credibility model of Morris (2026)
#' (see [logistic_credibility()]) with the No-U-Turn sampler, every chain
#' starting at the posterior mode found by the MAP fit. The model is the same
#' joint model without bounds (the brms model of the paper has none), so the
#' mode is the MAP fit's, and that fit must converge (otherwise an error asks
#' for more iterations or starts). Every sampled parameter needs a proper
#' prior, except the gamma's and Tweedie's log shapes (`log_shape`,
#' `log_shape.log_exposure`), which may be left flat; the negative binomial's
#' size may not, since its likelihood tends to the Poisson's as the size grows
#' (give it a normal prior, a `log_shape_gamma` prior or a fixed value). The
#' `"listing_2"` preset puts brms's default `Gamma(0.01, 0.01)` prior on the
#' shape `exp(log_shape)`, as the paper's fit does. The
#' method and formulas are documented in the
#' [Rust reference](https://docs.rs/prospicio-bayes/latest/prospicio_bayes/credibility/struct.BayesLogisticCredibility.html).
#'
#' `bayes_logistic_credibility_paper()` is the paper's Listing 2: the gamma
#' likelihood with a constant shape, one decay rate per exposure band (the
#' panel needs three), `weight_exponent = 1`, the `"listing_2"` priors and
#' the paper's sampler (four chains of 1000 warm-up and 1000 kept draws,
#' target acceptance 0.97, seed 48).
#'
#' `bayes_logistic_credibility_account()` gives each chosen row's posterior
#' of `Z`, the decay rate `lambda`, the rate and the absolute rate (rate
#' times the calendar mean); `bayes_logistic_credibility_conservative()` the
#' conservative rate `R*(q)` of Morris (2026, equation 9), the `q` quantile of
#' the rate's posterior (parameter uncertainty only);
#' `bayes_logistic_credibility_predictive()` the joint posterior predictive
#' of the chosen rows' outcomes (each simulation draws a posterior draw, then
#' every row's outcome given it); `bayes_logistic_credibility_intervals()`
#' each row's equal-tailed posterior predictive interval, from one outcome
#' per posterior draw (for counts the ends are counts), and
#' `bayes_logistic_credibility_coverage()` their coverage, overall and by
#' exposure band. `bayes_logistic_credibility_loo()` is PSIS-LOO on the
#' weighted pointwise log-likelihood (each estimation row's case weight
#' times its log-likelihood, as brms gives it under weights; observation
#' level, so optimistic for panel data), and
#' `bayes_logistic_credibility_compare()` the difference of two fits' ELPD
#' on the same estimation rows, outcomes and case weights (the scored counts
#' or ratios, matched after aligning the account and period keys), its
#' standard error and their ratio.
#'
#' @inheritParams logistic_credibility
#' @param priors A preset (`"listing_2"`, `"listing_4"`, `"companion_map"`)
#'   or a named list of `c(mean, sd)` pairs, as for [logistic_credibility()]
#'   (with `log_shape_gamma`); every sampled parameter needs one, except the
#'   gamma's and Tweedie's log shapes.
#' @param chains,tune,draws Chains, warm-up draws per chain and kept draws
#'   per chain.
#' @param n_starts Number of starts of the MAP fit the chains start from.
#' @param sampler_seed Seed of the sampler; a fit replays from it.
#' @param target_accept Target mean acceptance rate of the step-size
#'   adaptation.
#' @param max_depth Largest tree depth.
#' @param fit,other Fits from `bayes_logistic_credibility()`.
#' @param panel The training panel, or one built from it with
#'   [experience_panel_new()].
#' @param rows `NULL` for every panel row, or a logical vector, one per panel
#'   row; required by `bayes_logistic_credibility_coverage()` (typically the
#'   held-out rows).
#' @param level Nominal coverage of the equal-tailed intervals.
#' @param q Probability of the conservative rate, in `(0, 1)`.
#' @param n_sims Number of simulations of the predictive.
#' @param seed In `bayes_logistic_credibility()`, the seed of the MAP fit's
#'   uniform starts (as in [logistic_credibility()]); in the predictive
#'   functions, the seed of the simulation.
#' @returns `bayes_logistic_credibility()`: a list of class
#'   `bayes_logistic_credibility_fit` with `names`, `free_names` (the sampled
#'   parameters), `posterior_mean` (every parameter, fixed ones at their
#'   values), `draws` (a matrix, one row per kept draw chain by chain, one
#'   column per sampled parameter), `summary` (a data frame of `parameter`,
#'   `mean`, `sd`, `q05`, `q50`, `q95`, `rhat`, `ess_bulk`, `ess_tail`),
#'   `diagnostics` (`divergences` per chain, `max_rhat`, `min_ess_bulk`,
#'   `min_ess_tail`, `n_draws`), `map` (the [logistic_credibility()] fit the
#'   chains start from), `map_log_density`, `chains`, `n_draws`,
#'   `divergences` and `sampler`.
#'   `bayes_logistic_credibility_parameters()`: a data frame of `parameter`,
#'   `mean`, `median`, `lower`, `upper` and `level` for each sampled
#'   parameter, then for the decay rates on their scale (`lambda` or
#'   `lambda.band:<label>`) when the decay design has only an intercept and
#'   band columns.
#'   `bayes_logistic_credibility_plug_in()`: the components data frame of
#'   [logistic_credibility_predict()] at the posterior mean parameters.
#'   `bayes_logistic_credibility_account()`: a data frame of `row`,
#'   `account`, `period`, then `mean`, `sd`, `lower` and `upper` of `z`,
#'   `decay`, `rate` and `absolute_rate` (as `z_mean`, ...), and
#'   `plug_in_absolute_rate`; attribute `level`.
#'   `bayes_logistic_credibility_conservative()`: a data frame of `row`,
#'   `rate` and `absolute_rate`; attribute `q`.
#'   `bayes_logistic_credibility_predictive()`: a [predictive_distribution()]
#'   keyed by `account` and `period`.
#'   `bayes_logistic_credibility_intervals()`: a data frame of `mean`,
#'   `shape`, `lower`, `upper` and `observed` per panel row, attributes
#'   `level` and `target`, as [logistic_credibility_predictive()].
#'   `bayes_logistic_credibility_coverage()`: as
#'   [logistic_credibility_coverage()].
#'   `bayes_logistic_credibility_log_likelihood()`: the weighted pointwise
#'   log-likelihood, a matrix of draws by estimation rows (columns named
#'   `account:period`).
#'   `bayes_logistic_credibility_loo()`: a list of `estimates` (`elpd`, `se`,
#'   `p`, `ic`), `pointwise`, `pareto_k` and `k_threshold`.
#'   `bayes_logistic_credibility_compare()`: a list of `elpd_diff` (`fit`
#'   minus `other`), `se`, `ratio` and `n`.
#' @export
#' @examples
#' accounts <- rep(c("A", "B", "C", "D", "E", "F"), each = 4)
#' periods <- rep(2000:2003, times = 6)
#' exposure <- c(100, 110, 120, 130, 300, 310, 320, 330, 900, 950, 1000, 1050,
#'               150, 160, 170, 180, 600, 620, 640, 660, 2000, 2100, 2200, 2300)
#' ratios <- c(0.9, 0.8, 1.0, 0.95, 0.6, 0.7, 0.65, 0.7, 0.75, 0.72, 0.78, 0.74,
#'             1.1, 1.2, 1.0, 1.15, 0.5, 0.55, 0.6, 0.52, 0.7, 0.71, 0.69, 0.7)
#' panel <- experience_panel(accounts, periods, exposure, ratios,
#'                           is_train = periods < 2003, max_lags = 3)
#' fit <- bayes_logistic_credibility(panel, chains = 2, tune = 200, draws = 200)
#' fit$diagnostics$max_rhat
#' bayes_logistic_credibility_parameters(fit, level = 0.9)
#' bayes_logistic_credibility_conservative(fit, panel, q = 0.95,
#'                                         rows = periods == 2003)
bayes_logistic_credibility <- function(panel, blend = c("arithmetic", "geometric"),
                                       complement = c("loglinear", "fixed"),
                                       complement_features = c("intercept", "log_exposure"),
                                       z_features = c("intercept", "log_lookback_exposure"),
                                       decay_features = "scalar", weight_exponent = 1,
                                       priors = "listing_2", fixed = NULL,
                                       fixed_complement = NULL, n_starts = 5, seed = 48,
                                       tolerance = 1e-8, max_iterations = 200,
                                       family = c("gamma", "tweedie", "poisson",
                                                  "negative_binomial"),
                                       power = NULL,
                                       dispersion = c("constant", "by_exposure"),
                                       chains = 4, tune = 1000, draws = 1000,
                                       sampler_seed = 48, target_accept = 0.97,
                                       max_depth = 10) {
  .check_panel(panel)
  blend <- match.arg(blend)
  complement <- match.arg(complement)
  family <- match.arg(family)
  dispersion <- match.arg(dispersion)
  pr <- .prior_spec(priors)
  if (!is.null(fixed) && (!is.numeric(fixed) || is.null(names(fixed)))) {
    stop("fixed must be a named numeric vector", call. = FALSE)
  }
  ptr <- rust_result(bayes_logistic_credibility_rust(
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
    if (is.null(fixed)) character() else names(fixed),
    if (is.null(fixed)) double() else as.double(fixed),
    if (is.null(fixed_complement)) double() else as.double(fixed_complement),
    .check_scalar_num(n_starts, "n_starts"),
    .check_scalar_num(seed, "seed"),
    .check_scalar_num(tolerance, "tolerance"),
    .check_scalar_num(max_iterations, "max_iterations"),
    .check_scalar_num(chains, "chains"),
    .check_scalar_num(tune, "tune"),
    .check_scalar_num(draws, "draws"),
    .check_scalar_num(sampler_seed, "sampler_seed"),
    .check_scalar_num(target_accept, "target_accept"),
    .check_scalar_num(max_depth, "max_depth")
  ))
  v <- ptr$values()
  draws_m <- ptr$draws()
  colnames(draws_m) <- v$free_names
  summary <- as.data.frame(rust_result(ptr$summary()), stringsAsFactors = FALSE)
  structure(
    list(
      names = v$names,
      free_names = v$free_names,
      posterior_mean = stats::setNames(v$posterior_mean, v$names),
      draws = draws_m,
      summary = summary,
      diagnostics = rust_result(ptr$diagnostics()),
      map = .logistic_credibility_fit(ptr$map()),
      map_log_density = v$map_log_density,
      chains = v$chains,
      n_draws = v$n_draws,
      divergences = v$divergences,
      sampler = v$sampler,
      .ptr = ptr
    ),
    class = "bayes_logistic_credibility_fit"
  )
}

#' @rdname bayes_logistic_credibility
#' @export
bayes_logistic_credibility_paper <- function(panel, chains = 4, tune = 1000, draws = 1000,
                                             sampler_seed = 48, target_accept = 0.97,
                                             max_depth = 10) {
  bayes_logistic_credibility(
    panel,
    decay_features = "bands", weight_exponent = 1, priors = "listing_2",
    chains = chains, tune = tune, draws = draws, sampler_seed = sampler_seed,
    target_accept = target_accept, max_depth = max_depth
  )
}

.check_bayes_fit <- function(fit, name = "fit") {
  if (!inherits(fit, "bayes_logistic_credibility_fit")) {
    stop(sprintf("%s must come from bayes_logistic_credibility()", name), call. = FALSE)
  }
}

.rows_spec <- function(rows) {
  if (is.null(rows)) {
    return(logical())
  }
  if (!is.logical(rows)) stop("rows must be NULL or a logical vector", call. = FALSE)
  rows
}

.fc_spec <- function(fixed_complement) {
  if (is.null(fixed_complement)) double() else as.double(fixed_complement)
}

#' @rdname bayes_logistic_credibility
#' @export
bayes_logistic_credibility_parameters <- function(fit, level = 0.95) {
  .check_bayes_fit(fit)
  as.data.frame(
    rust_result(fit$.ptr$intervals(.check_scalar_num(level, "level"))),
    stringsAsFactors = FALSE
  )
}

#' @rdname bayes_logistic_credibility
#' @export
bayes_logistic_credibility_plug_in <- function(fit, panel, fixed_complement = NULL) {
  .check_bayes_fit(fit)
  .check_panel(panel)
  .components_df(rust_result(fit$.ptr$plug_in(panel$.ptr, .fc_spec(fixed_complement))))
}

#' @rdname bayes_logistic_credibility
#' @export
bayes_logistic_credibility_account <- function(fit, panel, rows = NULL, level = 0.95,
                                               fixed_complement = NULL) {
  .check_bayes_fit(fit)
  .check_panel(panel)
  r <- rust_result(fit$.ptr$account_posterior(
    panel$.ptr, .rows_spec(rows), .check_scalar_num(level, "level"),
    .fc_spec(fixed_complement)
  ))
  out <- data.frame(row = r$rows, account = r$accounts, period = r$periods,
                    stringsAsFactors = FALSE)
  for (part in c("z", "decay", "rate", "absolute_rate")) {
    for (stat in c("mean", "sd", "lower", "upper")) {
      out[[paste(part, stat, sep = "_")]] <- r[[part]][[stat]]
    }
  }
  out$plug_in_absolute_rate <- r$plug_in_absolute_rate
  attr(out, "level") <- r$level
  out
}

#' @rdname bayes_logistic_credibility
#' @export
bayes_logistic_credibility_conservative <- function(fit, panel, q = 0.95, rows = NULL,
                                                    fixed_complement = NULL) {
  .check_bayes_fit(fit)
  .check_panel(panel)
  r <- rust_result(fit$.ptr$conservative_rate(
    panel$.ptr, .check_scalar_num(q, "q"), .rows_spec(rows), .fc_spec(fixed_complement)
  ))
  out <- data.frame(row = r$rows, rate = r$rate, absolute_rate = r$absolute_rate)
  attr(out, "q") <- r$q
  out
}

#' @rdname bayes_logistic_credibility
#' @export
bayes_logistic_credibility_predictive <- function(fit, panel, rows = NULL, n_sims = 10000,
                                                  seed = 0, fixed_complement = NULL) {
  .check_bayes_fit(fit)
  .check_panel(panel)
  predictive_distribution(ptr = rust_result(fit$.ptr$predictive(
    panel$.ptr, .rows_spec(rows), .check_scalar_num(n_sims, "n_sims"),
    .check_scalar_num(seed, "seed"), .fc_spec(fixed_complement)
  )))
}

#' @rdname bayes_logistic_credibility
#' @export
bayes_logistic_credibility_intervals <- function(fit, panel, level = 0.95, seed = 0,
                                                 fixed_complement = NULL) {
  .check_bayes_fit(fit)
  .check_panel(panel)
  r <- rust_result(fit$.ptr$predictive_intervals(
    panel$.ptr, .check_scalar_num(level, "level"), .check_scalar_num(seed, "seed"),
    .fc_spec(fixed_complement)
  ))
  out <- data.frame(mean = r$mean, shape = r$shape, lower = r$lower, upper = r$upper,
                    observed = r$observed)
  attr(out, "level") <- r$level
  attr(out, "target") <- r$target
  out
}

#' @rdname bayes_logistic_credibility
#' @export
bayes_logistic_credibility_coverage <- function(fit, panel, rows, level = 0.95, seed = 0,
                                                fixed_complement = NULL) {
  .check_bayes_fit(fit)
  .check_panel(panel)
  if (!is.logical(rows)) stop("rows must be a logical vector", call. = FALSE)
  r <- rust_result(fit$.ptr$coverage(
    panel$.ptr, rows, .check_scalar_num(level, "level"), .check_scalar_num(seed, "seed"),
    .fc_spec(fixed_complement)
  ))
  r$bands <- as.data.frame(r$bands, stringsAsFactors = FALSE)
  r
}

#' @rdname bayes_logistic_credibility
#' @export
bayes_logistic_credibility_log_likelihood <- function(fit) {
  .check_bayes_fit(fit)
  r <- fit$.ptr$log_likelihood()
  m <- r$values
  colnames(m) <- paste(r$accounts, r$periods, sep = ":")
  m
}

#' @rdname bayes_logistic_credibility
#' @export
bayes_logistic_credibility_loo <- function(fit) {
  .check_bayes_fit(fit)
  r <- rust_result(fit$.ptr$loo())
  r$estimates <- stats::setNames(r$estimates, c("elpd", "se", "p", "ic"))
  r
}

#' @rdname bayes_logistic_credibility
#' @export
bayes_logistic_credibility_compare <- function(fit, other) {
  .check_bayes_fit(fit)
  .check_bayes_fit(other, "other")
  rust_result(fit$.ptr$compare(other$.ptr))
}
