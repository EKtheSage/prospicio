library(prospicio)
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

# target_fit(): a severity family fitted to target statistics (#1325), the
# twin of python/tests/test_probability_target_fit.py. The references are
# the families' closed forms.

# A lognormal from a mean and a coefficient of variation. With
# w = 1 + cv^2 = 2: sdlog^2 = log(w), meanlog = log(mean) - sdlog^2 / 2, the
# skewness (w + 2) sqrt(w - 1) = 4 and the excess kurtosis
# w^4 + 2 w^3 + 3 w^2 - 6 = 38.
fit <- target_fit("lognormal", mean = 100, cv = 1)
stopifnot(identical(names(fit), c("family", "distribution", "inner", "wrappers", "parameters",
                                  "objective", "converged", "table", "statistics")),
          identical(fit$family, "lognormal"), S7::S7_inherits(fit$distribution, lognormal),
          identical(names(fit$parameters), c("meanlog", "sdlog")),
          identical(names(fit$statistics),
                    c("mean", "std_dev", "cv", "skewness", "excess_kurtosis")),
          fit$objective < 1e-20, isTRUE(fit$converged))
near(fit$parameters, c(log(100) - log(2) / 2, sqrt(log(2))), 1e-9)
near(fit$statistics, c(100, 100, 1, 4, 38), 1e-9)
near(mean(fit$distribution), 100, 1e-9)

# A gamma from a mean and a skewness: the skewness is 2 / sqrt(shape), so 1
# is shape 4, and scale = mean / shape = 25; the coefficient of variation is
# 1 / sqrt(shape) = 0.5, the standard deviation sqrt(shape) * scale = 50,
# which is not the mean, and the excess kurtosis 6 / shape = 1.5.
fit <- target_fit("gamma", mean = 100, skewness = 1)
near(fit$parameters[c("shape", "scale")], c(4, 25), 1e-7)
near(fit$statistics[["mean"]], 100, 1e-8)
near(fit$statistics[["std_dev"]], 50, 1e-8)
near(fit$statistics[["cv"]], 0.5, 1e-8)
near(fit$statistics[["excess_kurtosis"]], 1.5, 1e-7)
near(variance(fit$distribution), variance(gamma_distribution(4, 25)), 1e-7)

# A Weibull from two quantiles, Q(p) = scale (-log(1 - p))^(1 / shape):
# Q(0.99) / Q(0.5) = (log(100) / log(2))^(1 / shape) = 9 gives the shape and
# Q(0.5) = 1000 the scale.
fit <- target_fit("weibull", probs = c(0.5, 0.99), quantiles = c(1000, 9000))
shape <- log(log(100) / log(2)) / log(9)
near(fit$parameters[c("shape", "scale")], c(shape, 1000 / log(2)^(1 / shape)), 1e-7)
near(fit$table$fitted, c(1000, 9000), 1e-7)
near(quantile(fit$distribution, c(0.5, 0.99)), c(1000, 9000), 1e-7)

# The table: the moments in the order of the arguments, then the quantiles
# by increasing probability, each with its value and its weight.
fit <- target_fit("gamma", cv = 0.5, probs = c(0.9, 0.5), quantiles = c(200, 90), mean = 100,
                  weights = c(cv = 2), quantile_weights = c(0.5, 3))
t <- fit$table
stopifnot(is.data.frame(t),
          identical(names(t), c("statistic", "probability", "target", "fitted",
                                "relative_error", "weight")),
          identical(t$statistic, c("mean", "cv", "quantile", "quantile")),
          identical(t$probability, c(NA, NA, 0.5, 0.9)),
          identical(t$target, c(100, 0.5, 90, 200)),
          identical(t$weight, c(1, 2, 3, 0.5)),
          all(is.finite(t$fitted)))
near(t$relative_error, (t$fitted - t$target) / t$target)
near(fit$objective, sum(t$weight * t$relative_error^2), 1e-9)
# Weights in another order than the arguments go to their targets by name.
fit <- target_fit("gamma", mean = 100, cv = 0.5, skewness = 2, weights = c(skewness = 3, mean = 2))
stopifnot(identical(fit$table$weight, c(2, 1, 3)))
# All five moments, given in another order than the arguments': the rows are
# mean, std_dev, cv, skewness, excess_kurtosis. The targets are the gamma's
# of shape 4 and scale 25 above, so the fit meets every one.
fit <- target_fit("gamma", excess_kurtosis = 1.5, skewness = 1, cv = 0.5, std_dev = 50, mean = 100,
                  weights = c(excess_kurtosis = 5, cv = 3, std_dev = 2, skewness = 4))
t <- fit$table
stopifnot(identical(t$statistic, c("mean", "std_dev", "cv", "skewness", "excess_kurtosis")),
          identical(t$probability, rep(NA_real_, 5)),
          identical(t$target, c(100, 50, 0.5, 1, 1.5)),
          identical(t$weight, c(1, 2, 3, 4, 5)))
near(t$fitted, t$target, 1e-6)
near(unname(fit$statistics), t$target, 1e-6)

# A target with a weight of zero is reported and not fitted: the rest is met
# exactly, and its fitted value is the lognormal's skewness of 4.
fit <- target_fit("lognormal", mean = 100, cv = 1, skewness = 6, weights = c(skewness = 0))
near(fit$statistics[c("mean", "cv")], c(100, 1), 1e-7)
near(fit$table$fitted[3], 4, 1e-6)
near(fit$table$relative_error[3], (4 - 6) / 6, 1e-6)

# A statistic that does not exist is NA. A Lomax has cv^2 = alpha / (alpha - 2),
# so a coefficient of variation of 2 is alpha = 8 / 3, below the 3 a skewness
# needs; its mean is scale / (alpha - 1), so scale = 100 * 5 / 3.
fit <- target_fit("lomax", mean = 100, cv = 2, skewness = 5, weights = c(skewness = 0))
near(fit$parameters[c("alpha", "scale")], c(8 / 3, 500 / 3), 1e-6)
near(mean(fit$distribution), 100, 1e-7)
# The family is the one asked for, not the class that holds it: a Lomax is a
# Burr distribution with gamma = 1.
stopifnot(identical(fit$family, "lomax"), S7::S7_inherits(fit$distribution, burr_distribution))
s <- fit$statistics
stopifnot(is.na(s[["skewness"]]), !is.nan(s[["skewness"]]), is.na(s[["excess_kurtosis"]]),
          !is.nan(s[["excess_kurtosis"]]), !anyNA(s[c("mean", "std_dev", "cv")]),
          identical(fit$table$fitted[3], NA_real_),
          identical(fit$table$relative_error[3], NA_real_))

# A start in the family's order.
fit <- target_fit("lognormal", mean = 100, cv = 1, start = c(4, 1))
near(fit$statistics[["skewness"]], 4, 1e-9)
expect_error_like(target_fit("lognormal", mean = 100, cv = 1, start = 4), "start must have 2")

# Errors: the core's, and the arguments'.
expect_error_like(target_fit("lognormal", cv = 1, skewness = 3), "scale")
expect_error_like(target_fit("lognormal", mean = 100, cv = 0), "not zero")
expect_error_like(target_fit("pareto", mean = 100, cv = 1), "threshold")
expect_error_like(target_fit("lognormal", mean = 100), "at least that many targets")
expect_error_like(target_fit("lognormal", probs = c(0.5, 0.5), quantiles = c(90, 200)), "twice")
expect_error_like(target_fit("lognormal", probs = c(0.5, 1.5), quantiles = c(90, 200)),
                  "between 0 and 1")
expect_error_like(target_fit("lognormal", mean = 100, cv = 1, weights = c(cv = -1)),
                  "not negative")
expect_error_like(target_fit("lognormal", mean = 100, cv = 1, weights = c(skewness = 2)),
                  "weights names skewness, which is no target")
expect_error_like(target_fit("lognormal", mean = 100, cv = 1, weights = c(median = 2)),
                  "the names of weights must be")
expect_error_like(target_fit("lognormal", mean = 100, cv = 1, weights = 2),
                  "the names of weights must be")
expect_error_like(target_fit("lognormal", mean = 100, cv = 1, weights = c(cv = 2, cv = 3)),
                  "weights names cv twice")
expect_error_like(target_fit("lognormal", mean = c(100, 200), cv = 1), "mean must be one number")
expect_error_like(target_fit("lognormal", mean = 100, probs = 0.5), "both probs and quantiles")
expect_error_like(target_fit("lognormal", mean = 100, probs = c(0.5, 0.9), quantiles = 90),
                  "same length")
expect_error_like(target_fit("lognormal", mean = 100, cv = 1, quantile_weights = 1),
                  "quantile_weights needs probs and quantiles")
expect_error_like(target_fit("lognormal", probs = c(0.5, 0.9), quantiles = c(90, 200),
                             quantile_weights = 1), "one weight for each of probs")
