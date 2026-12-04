source("R/prospicio/tests/helper.R")
library(prospicio)

# The Bayesian logistic credibility fit by NUTS (Morris 2026, #1236). The
# posterior and the paper's results are checked in Rust
# (validation/tests/models_bayes_logistic_credibility.rs); these checks
# reach every output, replay from the seed and refuse what the core refuses.
accounts <- rep(LETTERS[1:9], each = 6)
periods <- rep(2000:2005, times = 9)
exposure <- as.vector(outer(1 + 0.05 * (0:5), c(60, 120, 250, 400, 700, 1100, 1800, 3000, 5000)))
ratios <- c(
  0.92, 0.81, 1.04, 0.95, 0.86, 0.9,
  0.61, 0.72, 0.65, 0.7, 0.66, 0.69,
  0.75, 0.72, 0.79, 0.74, 0.77, 0.73,
  1.12, 1.2, 1.01, 1.15, 1.05, 1.1,
  0.51, 0.55, 0.61, 0.52, 0.58, 0.56,
  0.7, 0.71, 0.69, 0.7, 0.72, 0.71,
  1.4, 0.6, 1.1, 0.9, 1.3, 1.0,
  0.65, 0.66, 0.64, 0.67, 0.65, 0.66,
  0.82, 0.8, 0.84, 0.81, 0.83, 0.82
)
is_train <- periods < 2005
held_out <- !is_train
panel <- experience_panel(accounts, periods, exposure, ratios, is_train = is_train,
                          max_lags = 3)

fit <- bayes_logistic_credibility(panel, chains = 2, tune = 300, draws = 300,
                                  sampler_seed = 7)
stopifnot(inherits(fit, "bayes_logistic_credibility_fit"))
stopifnot(inherits(fit$map, "logistic_credibility_fit"))
near(fit$map_log_density, fit$map$log_posterior)
stopifnot(identical(fit$names, names(fit$map$coefficients)))
stopifnot(identical(fit$free_names, fit$names))
stopifnot(fit$chains == 2, fit$n_draws == 600)
stopifnot(identical(dim(fit$draws), c(600L, length(fit$free_names))))
stopifnot(identical(colnames(fit$draws), fit$free_names))
near(fit$posterior_mean[fit$free_names], colMeans(fit$draws), rel = 1e-12, abs = 1e-15)
stopifnot(identical(fit$summary$parameter, fit$free_names))
stopifnot(length(fit$diagnostics$divergences) == 2, fit$diagnostics$n_draws == 600)
stopifnot(fit$diagnostics$max_rhat < 1.05)
stopifnot(fit$divergences == sum(fit$diagnostics$divergences))
stopifnot(identical(fit$sampler$target_accept, 0.97))

# Replays from its seed; another seed gives other draws.
again <- bayes_logistic_credibility(panel, chains = 2, tune = 300, draws = 300,
                                    sampler_seed = 7)
stopifnot(identical(again$draws, fit$draws))
other <- bayes_logistic_credibility(panel, chains = 2, tune = 300, draws = 300,
                                    sampler_seed = 8)
stopifnot(!identical(other$draws, fit$draws))

pars <- bayes_logistic_credibility_parameters(fit, level = 0.9)
stopifnot(identical(pars$parameter, c(fit$free_names, "lambda")))
lam <- pars[pars$parameter == "lambda", ]
stopifnot(lam$lower > 0, lam$lower <= lam$median, lam$median <= lam$upper, lam$upper < 1)

plug <- bayes_logistic_credibility_plug_in(fit, panel)
stopifnot(nrow(plug) == length(accounts), all(c("z", "rate") %in% names(plug)))

acc <- bayes_logistic_credibility_account(fit, panel, rows = held_out, level = 0.9)
stopifnot(identical(acc$row, as.double(which(held_out))))
stopifnot(identical(acc$account, accounts[held_out]), all(acc$period == 2005))
for (part in c("z", "decay", "rate", "absolute_rate")) {
  lo <- acc[[paste0(part, "_lower")]]
  m <- acc[[paste0(part, "_mean")]]
  hi <- acc[[paste0(part, "_upper")]]
  stopifnot(all(lo <= m & m <= hi))
}
stopifnot(attr(acc, "level") == 0.9)

r50 <- bayes_logistic_credibility_conservative(fit, panel, q = 0.5, rows = held_out)
r95 <- bayes_logistic_credibility_conservative(fit, panel, q = 0.95, rows = held_out)
stopifnot(identical(r95$row, acc$row), all(r95$absolute_rate >= r50$absolute_rate))
stopifnot(all(acc$absolute_rate_lower <= r50$absolute_rate),
          all(r50$absolute_rate <= acc$absolute_rate_upper))
expect_error_like(bayes_logistic_credibility_conservative(fit, panel, q = 1), "q")

pd <- bayes_logistic_credibility_predictive(fit, panel, rows = held_out, n_sims = 2000, seed = 3)
stopifnot(S7::S7_inherits(pd, predictive_distribution))
stopifnot(identical(pd@dims, c("account", "period")), pd@n_sims == 2000)
stopifnot(nrow(pd@keys) == sum(held_out))
pd2 <- bayes_logistic_credibility_predictive(fit, panel, rows = held_out, n_sims = 2000, seed = 3)
stopifnot(identical(pd@ptr$draw_matrix(), pd2@ptr$draw_matrix()))

iv <- bayes_logistic_credibility_intervals(fit, panel, level = 0.9, seed = 1)
stopifnot(nrow(iv) == length(accounts), all(iv$lower <= iv$upper, na.rm = TRUE))
cov <- bayes_logistic_credibility_coverage(fit, panel, rows = held_out, level = 0.9, seed = 1)
stopifnot(cov$n == sum(held_out))
stopifnot(cov$covered == sum(iv$lower[held_out] <= iv$observed[held_out] &
                               iv$observed[held_out] <= iv$upper[held_out]))
stopifnot(is.data.frame(cov$bands))

ll <- bayes_logistic_credibility_log_likelihood(fit)
stopifnot(nrow(ll) == 600)
loo <- bayes_logistic_credibility_loo(fit)
stopifnot(length(loo$pointwise) == ncol(ll))
near(loo$estimates[["elpd"]], sum(loo$pointwise), rel = 1e-10)
same <- bayes_logistic_credibility_compare(fit, fit)
stopifnot(same$elpd_diff == 0, same$n == ncol(ll))

# Every sampled parameter needs a prior; the sampler is checked.
expect_error_like(
  bayes_logistic_credibility(panel, priors = NULL, chains = 1, tune = 10, draws = 10),
  "needs a prior on"
)
expect_error_like(bayes_logistic_credibility(panel, chains = 0), "at least one chain")
expect_error_like(bayes_logistic_credibility_loo(fit$map), "bayes_logistic_credibility()")
