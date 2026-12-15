library(prospicio)
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

# affine_distribution() with a negative shift (#1340): a severity whose origin
# lies below zero. Its moments, limited values and excess are those of the
# loss as it is, a layer attaches at zero or above, and what needs a loss from
# zero up refuses it with an error that gives the lower end of the support;
# the twin of python/tests/test_probability_negative_shift.py.

# exp(5 + 0.5 Z) - 100, negative with a probability of about 21%.
x <- lognormal(5, 0.5)
y <- affine_distribution(x, shift = -100)
stopifnot(y@scale == 1, y@shift == -100)

# The mean moves with the shift; the variance and the skewness, which is
# (w + 2) sqrt(w - 1) with w = exp(sdlog^2), do not.
w <- exp(0.25)
near(mean(y), exp(5.125) - 100, 1e-14)
near(variance(y), (w - 1) * exp(10.25), 1e-14)
near(skewness(y), (w + 2) * sqrt(w - 1), 1e-13)
stopifnot(cdf(y, -100) == 0, cdf(y, 0) > 0.2, cdf(y, 0) < 0.22)
q <- quantile(y, 0.05)
stopifnot(q < 0, quantile(y, 0) == -100)
near(cdf(y, q), 0.05, 1e-13)

# E[min(Y, l)] = -100 + E[min(X, l + 100)], also at a negative limit, and
# the limited value and the excess sum to the mean.
limits <- c(-50, 0, 80, 2000)
near(lev(y, limits), -100 + lev(x, limits + 100), 1e-14)
near(stop_loss(y, limits), stop_loss(x, limits + 100), 1e-14)
near(lev(y, limits) + stop_loss(y, limits), mean(y), 1e-13)
# At or below the lower end the limit is paid in full.
stopifnot(identical(lev(y, c(-150, -100)), c(-150, -100)), lev(y, 0) < 0)
stopifnot(stop_loss(y, -150) == mean(y) + 150)
# The tail value at risk at a level whose quantile is negative.
q <- quantile(y, 0.1)
stopifnot(q < 0)
near(TVaR(y, 0.1), q + stop_loss(y, q) / 0.9, 1e-14)

# A layer attaches at zero or above: the layer from zero pays the positive
# part, and a negative attachment is read as zero.
near(layer(y, 100, 25), layer(x, 100, 125), 1e-14)
near(layer(y, 100, 25), lev(y, 125) - lev(y, 25), 1e-12)
near(layer(y, 40, 0), lev(y, 40) - lev(y, 0), 1e-12)
stopifnot(layer(y, 40, -30) == layer(y, 40, 0), layer(y, Inf, 0) > mean(y))

# The document reads a negative shift back.
z <- dist_from_json(dist_to_json(y))
stopifnot(S7::S7_inherits(z, affine_distribution), z@shift == -100)
stopifnot(lev(z, -50) == lev(y, -50), mean(z) == mean(y))

# What needs a loss from zero up refuses it, naming the argument and giving
# the lower end.
refused <- function(expr, name) {
  expect_error_like(expr, "needs a loss that is not negative")
  expect_error_like(expr, paste0(name, " = -100"))
}
refused(truncated_distribution(y, 0, 500), "inner")
refused(policy_limits_distribution(y, 250, 1), "base")
refused(affine_distribution(y, scale = 2, shift = 500), "inner")
refused(discretize(y, 1, 1024, "rounding"), "source")
refused(discretize(y, 1, 1024, "local_moment"), "source")
refused(recommend_grid(poisson_count(8), y), "severity")
refused(ilf(y, 500, 100), "severity")
expect_error_like(affine_distribution(x, shift = -Inf), "must be finite")
# A negative shift that leaves the support above zero is an ordinary loss.
above <- affine_distribution(gamma_distribution(2, 50), shift = 40)
stopifnot(mean(truncated_distribution(affine_distribution(above, shift = -30), 20, 400)) > 20)

# A generalised Pareto from a negative location follows the same rules: a
# unit exponential less 1 has E[min(X, l)] = -exp(-(l + 1)) from -1 up.
g <- generalized_pareto(0, 1, location = -1)
l <- c(-0.5, 0, 0.5, 3)
near_abs(lev(g, l), -exp(-(l + 1)), 1e-15)
near_abs(stop_loss(g, l), exp(-(l + 1)), 1e-15)
stopifnot(lev(g, -2) == -2)
near_abs(skewness(g), 2, 1e-9)
expect_error_like(discretize(g, 0.01, 4096, "rounding"), "source = -1")

# A mixture with a negative component: its limited values are the weighted
# sum, and its skewness is NA (the route by the moments above the lower end
# does not serve it).
ga <- gamma_distribution(2, 60)
mixed <- mixture_distribution(c(0.4, 0.6), list(y, ga))
l <- c(-50, 0, 120)
near(lev(mixed, l), 0.4 * lev(y, l) + 0.6 * lev(ga, l), 1e-14)
near(lev(mixed, l) + stop_loss(mixed, l), mean(mixed), 1e-13)
stopifnot(is.na(skewness(mixed)))
