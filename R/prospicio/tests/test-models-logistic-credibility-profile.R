# Profile-likelihood intervals, the identification checks of the
# likelihood-ratio test and the Tweedie near power 2 in logistic credibility
# (issue #1235), against likelihoods and values written out here.

source("R/prospicio/tests/helper.R")
library(prospicio)

half_chi2 <- qchisq(0.95, 1) / 2
unbounded <- list(log_shape = c(-Inf, Inf), log_shape_slope = c(-Inf, Inf))
ratios_of <- function(n) rep(c(0.5, 0.5, 1.5, 1.5), length.out = n)

one_period_panel <- function(e1, n = 80) {
  experience_panel(sprintf("a%02d", seq_len(n)), rep(2000, n),
                   rep(c(1, e1), length.out = n), ratios_of(n), rep(TRUE, n))
}

gamma_fit <- function(panel, dispersion = "constant", fixed = NULL) {
  logistic_credibility(panel, complement = "fixed", z_features = "intercept",
                       decay_features = NULL, weight_exponent = 0,
                       fixed = c(z.intercept = 0, fixed), bounds = unbounded,
                       fixed_complement = rep(1, panel$n_rows),
                       dispersion = dispersion)
}

gamma_ll <- function(s, n = 80) {
  sum(dgamma(ratios_of(n), shape = exp(s), rate = exp(s), log = TRUE))
}

# An unbounded log shape: finite closed ends where the likelihood drops by
# half the chi-square quantile.
panel <- one_period_panel(exp(1))
fit <- gamma_fit(panel)
mle <- optimize(function(s) -gamma_ll(s), c(0, 3), tol = 1e-12)$minimum
top <- gamma_ll(mle)
lo <- uniroot(function(s) top - gamma_ll(s) - half_chi2, c(0, mle), tol = 1e-13)$root
hi <- uniroot(function(s) top - gamma_ll(s) - half_chi2, c(mle, 3), tol = 1e-13)$root
iv <- logistic_credibility_profile(fit, panel, "log_shape")
stopifnot(!iv$lower_open, !iv$upper_open)
near_abs(iv$lower, lo, 1e-6)
near_abs(iv$upper, hi, 1e-6)
near_abs(c(lo, mle, hi), c(0.979711, 1.290417, 1.574155), 1e-6)

# The dispersion slope, its refits and a panel that is not the training one.
slope <- gamma_fit(panel, "by_exposure")
iv <- logistic_credibility_profile(slope, panel, "log_shape.log_exposure")
near_abs(c(iv$lower, iv$upper), c(-0.596877, 0.596877), 1e-5)
for (end in c(iv$lower, iv$upper)) {
  refit <- gamma_fit(panel, "by_exposure", c(log_shape.log_exposure = end))
  near_abs(slope$log_likelihood - refit$log_likelihood, half_chi2, 1e-5)
}
expect_error_like(
  logistic_credibility_profile(slope, one_period_panel(exp(3)), "log_shape.log_exposure"),
  "not the fit's training panel"
)

# Every exposure 1: the slope moves no shape; open profile, refused test on
# either side, and one degree of freedom once exposures differ.
flat <- one_period_panel(1)
slope <- gamma_fit(flat, "by_exposure")
iv <- logistic_credibility_profile(slope, flat, "log_shape.log_exposure")
stopifnot(iv$lower_open, iv$upper_open, iv$lower == -Inf, iv$upper == Inf)
constant <- gamma_fit(flat)
expect_error_like(logistic_credibility_lrt(slope, constant), "moves no shape")
expect_error_like(logistic_credibility_lrt(constant, slope), "moves no shape")
nearby <- one_period_panel(1.001)
stopifnot(logistic_credibility_lrt(gamma_fit(nearby, "by_exposure"), gamma_fit(nearby))$df == 1)

# Count likelihood-ratio tests compare raw counts and calendar offsets.
accounts <- sprintf("A%d", 0:7)
periods <- c(1, 1, 1, 1, 1, 1, 1, 2)
exposure <- c(10, 12, 18, 26, 15, 36, 45, 19)
counts <- c(1, 4, 2, 6, 2, 9, 12, 0)
count_panel <- function(multiplier, last_mean) {
  experience_panel(accounts, periods, exposure, counts * multiplier, rep(TRUE, 8),
                   input = "count", calendar_normalization = "retrospective",
                   period_means = c("2" = last_mean))
}
original <- count_panel(1, 1)
for (family in c("poisson", "negative_binomial")) {
  extra <- if (family == "negative_binomial") c(log_shape = 1) else NULL
  model <- function(p, more = NULL) {
    logistic_credibility(p, family = family, z_features = "intercept",
                         decay_features = NULL, fixed = c(z.intercept = 0, extra, more))
  }
  full <- model(original)
  restricted <- c(complement.log_exposure = 0)
  stopifnot(logistic_credibility_lrt(full, model(original, restricted))$df == 1)
  expect_error_like(logistic_credibility_lrt(full, model(count_panel(2, 1), restricted)), "counts")
  expect_error_like(logistic_credibility_lrt(full, model(count_panel(1, 2), restricted)), "count offsets")
}

# The Tweedie at power 1 - 1e-6 from 2 (2e7 expected claims): values of an
# independent mode-centred Poisson mixture (validation/scripts/tweedie_large_lambda.py).
y <- tweedie(1, 0.05, 1.999999)
near_abs(cdf(y, 1), 0.52974271847, 1e-10)
near_abs(survival(y, 1), 1 - 0.52974271847, 1e-10)
near_abs(cdf(y, 100), 1, 1e-12)
near(quantile(y, 0.975), 1.4835426568, 1e-9)
near(quantile(y, 0.025), 0.6108259554, 1e-9)
