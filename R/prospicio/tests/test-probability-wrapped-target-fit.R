library(prospicio)
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

# target_fit() under fixed wrappers, and skewness() and excess_kurtosis() of
# any distribution (#1339), the twin of
# python/tests/test_probability_wrapped_target_fit.py. The references are
# closed forms.

# gamma(k, t), the integral of u^(k - 1) exp(-u) from 0 to t:
# (k - 1)! (1 - exp(-t) sum(t^i / i!, i < k)).
lower_gamma <- function(k, t) {
  i <- 0:(k - 1)
  factorial(k - 1) * (1 - exp(-t) * sum(t^i / factorial(i)))
}
# The skewness and the excess kurtosis from four raw moments.
shape_of <- function(m) {
  mu2 <- m[2] - m[1]^2
  mu3 <- m[3] - 3 * m[1] * m[2] + 2 * m[1]^3
  mu4 <- m[4] - 4 * m[1] * m[3] + 6 * m[1]^2 * m[2] - 3 * m[1]^4
  c(mu3 / mu2^1.5, mu4 / mu2^2 - 3)
}

# A lognormal(7.5, 1.1) for losses above 1000, capped at 50,000, fitted to
# its own mean, coefficient of variation and median (below the cap).
wrapped <- policy_limits_distribution(
  truncated_distribution(lognormal(7.5, 1.1), 1000, Inf), 50000, 1
)
median <- quantile(wrapped, 0.5)
stopifnot(median > 1000, median < 50000)
wrappers <- list(
  list(kind = "truncated", lower = 1000, upper = Inf),
  list(kind = "policy_limits", limits = 50000, weights = 1)
)
fit <- target_fit("lognormal", mean = mean(wrapped), cv = std_dev(wrapped) / mean(wrapped),
                  probs = 0.5, quantiles = median, wrappers = wrappers)
stopifnot(identical(names(fit), c("family", "distribution", "inner", "wrappers", "parameters",
                                  "objective", "converged", "table", "statistics")),
          identical(fit$family, "lognormal"), fit$objective < 1e-14,
          S7::S7_inherits(fit$inner, lognormal),
          S7::S7_inherits(fit$distribution, policy_limits_distribution),
          identical(fit$wrappers, wrappers))
near(fit$parameters[c("meanlog", "sdlog")], c(7.5, 1.1), 1e-5)
# The statistics are the wrapped loss's, the parameters the lognormal's.
near(mean(fit$distribution), mean(wrapped), 1e-7)
near(fit$statistics[["mean"]], mean(wrapped), 1e-7)
stopifnot(mean(fit$inner) < 0.9 * mean(wrapped))
near_abs(fit$statistics[["skewness"]], skewness(wrapped), 1e-6)
near_abs(fit$statistics[["excess_kurtosis"]], excess_kurtosis(wrapped), 1e-5)

# 2 X + 100 for a gamma(2.5, 400): mean 2100, standard deviation
# 800 sqrt(2.5).
moved <- affine_distribution(gamma_distribution(2.5, 400), 2, 100)
fit <- target_fit("gamma", mean = 2100, cv = 800 * sqrt(2.5) / 2100, probs = 0.9,
                  quantiles = quantile(moved, 0.9),
                  wrappers = list(list(kind = "affine", scale = 2, shift = 100)))
near(fit$parameters[c("shape", "scale")], c(2.5, 400), 1e-5)
stopifnot(S7::S7_inherits(fit$distribution, affine_distribution),
          S7::S7_inherits(fit$inner, gamma_distribution))

# No wrappers: the member itself, and an empty list.
fit <- target_fit("lognormal", mean = 100, cv = 1)
stopifnot(identical(fit$wrappers, list()), S7::S7_inherits(fit$inner, lognormal),
          identical(mean(fit$inner), mean(fit$distribution)))
near(target_fit("lognormal", mean = 100, cv = 1, wrappers = list())$parameters, fit$parameters, 0)

# skewness() and excess_kurtosis() of the body families. Gamma:
# 2 / sqrt(shape) and 6 / shape. Exponential: 2 and 6. Lognormal with a
# coefficient of variation of 1: w = 2, so 4 and 38.
near(skewness(gamma_distribution(4, 25)), 1, 1e-14)
near(excess_kurtosis(gamma_distribution(4, 25)), 1.5, 1e-14)
near(skewness(exponential_distribution(70)), 2, 1e-12)
near(excess_kurtosis(exponential_distribution(70)), 6, 1e-12)
near(skewness(lognormal_from_mean_cv(100, 1)), 4, 1e-12)
near(excess_kurtosis(lognormal_from_mean_cv(100, 1)), 38, 1e-12)
# The fit reports the same numbers.
stopifnot(identical(fit$statistics[["skewness"]], skewness(fit$distribution)),
          identical(fit$statistics[["excess_kurtosis"]], excess_kurtosis(fit$distribution)))

# An exponential with mean 100 capped at L:
# E[min(X, L)^k] = k theta^k gamma(k, L / theta).
theta <- 100
limit <- 150
raw <- vapply(1:4, function(k) k * theta^k * lower_gamma(k, limit / theta), 0)
capped <- policy_limits_distribution(gamma_distribution(1, theta), limit, 1)
near(mean(capped), raw[1], 1e-12)
near_abs(c(skewness(capped), excess_kurtosis(capped)), shape_of(raw), 1e-9)
# Truncated to (50, 300]: Y = X - 50 has the density of an exponential cut
# at 250, so E[Y^k] = theta^k gamma(k + 1, 2.5) / (1 - exp(-2.5)).
y <- vapply(1:4, function(k) theta^k * lower_gamma(k + 1, 2.5) / -expm1(-2.5), 0)
cut <- truncated_distribution(gamma_distribution(1, theta), 50, 300)
near_abs(c(skewness(cut), excess_kurtosis(cut)), shape_of(y), 1e-9)
# A scale and a shift change neither.
moved <- affine_distribution(gamma_distribution(4, 25), 3, 1000)
stopifnot(identical(skewness(moved), skewness(gamma_distribution(4, 25))),
          identical(excess_kurtosis(moved), excess_kurtosis(gamma_distribution(4, 25))))

# A statistic that does not exist is NA: a Pareto has a k-th moment for
# alpha above k, and its skewness is 2 (1 + a) / (a - 3) sqrt((a - 2) / a).
stopifnot(is.na(skewness(pareto(100, 2.5))), !is.nan(skewness(pareto(100, 2.5))),
          is.na(excess_kurtosis(pareto(100, 3.5))))
near(skewness(pareto(100, 3.5)), 2 * 4.5 / 0.5 * sqrt(1.5 / 3.5), 1e-9)
# A cap gives every moment.
stopifnot(is.finite(excess_kurtosis(policy_limits_distribution(pareto(100, 3.5), 500, 1))))

# Draws 1, 2, 3 and 10: mean 4, central moments 12.5, 45 and 348.5.
near(skewness(sampled(c(1, 2, 3, 10))), 45 / 12.5^1.5, 1e-14)
near(excess_kurtosis(sampled(c(1, 2, 3, 10))), 348.5 / 156.25 - 3, 1e-14)
# Mass 0.2 at 1 and 0.8 at 0: (1 - 2 p) / sqrt(p (1 - p)).
near(skewness(grid_distribution(1, c(0.8, 0.2))), 0.6 / 0.4, 1e-13)

# Errors: the wrappers' own constructors refuse the terms, before any fit.
refused <- function(wrappers, pattern) {
  expect_error_like(target_fit("lognormal", mean = 100, cv = 1, wrappers = wrappers), pattern)
}
cap <- list(kind = "policy_limits", limits = 5000, weights = 1)
refused(list(list(kind = "policy_limits", limits = c(100, 200), weights = 1)), "weights")
refused(list(list(kind = "truncated", lower = 500, upper = 500)), "upper")
refused(list(list(kind = "affine", scale = 0, shift = 1)), "scale")
# A window above an earlier cap has no probability.
refused(list(cap, list(kind = "truncated", lower = 6000, upper = Inf)), "positive probability")
# The lists themselves.
refused(list(list(kind = "capped", limit = 5000)), "kind must be")
refused(list(list(lower = 0, upper = 1)), "kind must be")
refused(list(list(kind = "truncated", lower = 1000)), "needs upper")
refused(list(list(kind = "affine", scale = 2, shift = 1, upper = 3)), "not upper")
refused(list(list(kind = "truncated", lower = c(1, 2), upper = 5)), "one number")
refused(cap, "list of named lists")
refused("truncated", "list of named lists")
