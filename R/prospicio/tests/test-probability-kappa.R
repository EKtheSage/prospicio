library(prospicio)
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

# kappa_distribution(): Hosking's four-parameter kappa distribution (#1338),
# against its distribution function written out, its special cases, the
# reference table of validation/reference/kappa_reference.csv and
# generalized_pareto() where they are the same distribution; the twin of
# python/tests/test_probability_kappa.py.

# Construction and the parameters.
d <- kappa_distribution(-2, 3, -0.2, 0.5)
stopifnot(d@xi == -2, d@alpha == 3, d@k == -0.2, d@h == 0.5)
stopifnot(identical(capture.output(print(d)), "<kappa_distribution> xi = -2, alpha = 3, k = -0.2, h = 0.5"))
stopifnot(S7::S7_inherits(d, distribution))
for (bad in list(c(0, 0, 0.1, 0.1), c(0, -1, 0.1, 0.1), c(0, Inf, 0.1, 0.1))) {
  expect_error_like(kappa_distribution(bad[1], bad[2], bad[3], bad[4]), "must be finite and positive")
}
for (bad in list(c(NaN, 1, 0.1, 0.1), c(0, 1, Inf, 0.1), c(0, 1, 0.1, NaN))) {
  expect_error_like(kappa_distribution(bad[1], bad[2], bad[3], bad[4]), "must be finite")
}

# The distribution function is F(x) = (1 - h (1 - k z)^(1/k))^(1/h) with
# z = (x - xi) / alpha, and the quantile is its inverse.
for (para in list(c(-2, 3, -0.2, 0.5), c(10, 2, 0.3, -0.5), c(0, 1, -0.2, -1))) {
  xi <- para[1]; alpha <- para[2]; k <- para[3]; h <- para[4]
  m <- kappa_distribution(xi, alpha, k, h)
  x <- xi + alpha * c(-0.5, 0, 1, 2.5)
  want <- (1 - h * (1 - k * (x - xi) / alpha)^(1 / k))^(1 / h)
  near(cdf(m, x), want, 1e-13)
  near_abs(cdf(m, x) + survival(m, x), 1, 1e-14)
  near(quantile(m, cdf(m, x)), x, 1e-12, 1e-12)
  stopifnot(identical(VaR(m, 0.5), quantile(m, 0.5)))
}
# h = 1 and k = 0: the exponential distribution from 2 with mean 3.
e <- kappa_distribution(2, 3, 0, 1)
near(cdf(e, 5), 1 - exp(-1), 1e-14)
near(quantile(e, 0.5), 2 + 3 * log(2), 1e-14)
near(mean(e), 5, 1e-13)
# h = 0 and k = 0: the Gumbel distribution.
g <- kappa_distribution(0, 1, 0, 0)
near(cdf(g, 0.5), exp(-exp(-0.5)), 1e-14)
near(quantile(g, 0.5), -log(log(2)), 1e-13)
near(mean(g), -digamma(1), 1e-13)
near(variance(g), pi^2 / 6, 1e-13)
near_abs(excess_kurtosis(g), 2.4, 1e-10)
expect_error_like(quantile(e, 1.5), "is not in [0, 1]")

# The ends of the support. h > 0: xi + alpha (1 - h^-k) / k below; k > 0:
# xi + alpha / k above; h <= 0 with k < 0: xi + alpha / k below.
near(d@lower_bound, -2 + 3 * (1 - 0.5^0.2) / -0.2, 1e-13)
stopifnot(d@upper_bound == Inf, identical(quantile(d, c(0, 1)), c(d@lower_bound, d@upper_bound)))
stopifnot(identical(cdf(d, c(d@lower_bound - 0.01, Inf)), c(0, 1)))
b <- kappa_distribution(10, 2, 0.3, -0.5)
stopifnot(b@lower_bound == -Inf, cdf(b, b@upper_bound + 0.01) == 1)
near(b@upper_bound, 10 + 2 / 0.3, 1e-14)
near(kappa_distribution(0, 1, -0.2, -1)@lower_bound, -5, 1e-14)
near(kappa_distribution(1, 0.5, 0, 0.5)@lower_bound, 1 + 0.5 * log(0.5), 1e-14)

# The reference table: set D of validation/reference/kappa_reference.csv
# (xi = -2, alpha = 3, k = -0.2, h = 0.5).
table <- function(...) reference("kappa_reference.csv", set = "D", ...)
near(quantile(d, 0.5), table(quantity = "quantile", arg = "0.5"), 1e-12)
near(cdf(d, 0), table(quantity = "cdf", arg = "0"), 1e-12)
near(cdf(d, 10), table(quantity = "cdf", arg = "10"), 1e-12)
near(d@lower_bound, table(quantity = "lower"), 1e-12)
near(mean(d), table(quantity = "mean"), 1e-11)
near(sqrt(variance(d)), table(quantity = "sd"), 1e-11)
near(skewness(d), table(quantity = "skewness"), 1e-11)
near(excess_kurtosis(d), table(quantity = "excess_kurtosis"), 1e-11)

# With h = 1 it is the generalised Pareto, whose shape is minus Hosking's k.
# The limited values and the layers are quadratures here and closed forms
# there, of the loss as it is from a negative location too.
for (para in list(c(0, 1, -0.2), c(-2, 3, 0.3), c(5, 2, 0))) {
  xi <- para[1]; alpha <- para[2]; k <- para[3]
  m <- kappa_distribution(xi, alpha, k, 1)
  gp <- generalized_pareto(-k, alpha, location = xi)
  stopifnot(m@lower_bound == xi)
  x <- quantile(gp, c(0.01, 0.5, 0.99))
  near(quantile(m, c(0.01, 0.5, 0.99)), x, 1e-13)
  near(cdf(m, x), cdf(gp, x), 1e-13)
  near(survival(m, x), survival(gp, x), 1e-13)
  near(mean(m), mean(gp), 1e-13)
  near(variance(m), variance(gp), 1e-13)
  limits <- xi + alpha * c(0.5, 3)
  near(lev(m, limits), lev(gp, limits), 1e-9)
  near(stop_loss(m, limits), stop_loss(gp, limits), 1e-9)
  near(layer(m, 2, 1), layer(gp, 2, 1), 1e-9)
}

# The moments where they do not exist: the upper tail of a negative k (the
# moment of order r needs r k > -1), and the lower tail of a positive k
# under a negative h (r k < -1 / h).
stopifnot(mean(kappa_distribution(0, 1, -1, 1)) == Inf)
heavy <- kappa_distribution(0, 1, -0.4, 1)
stopifnot(is.finite(mean(heavy)), is.finite(variance(heavy)),
          is.na(skewness(heavy)), is.na(excess_kurtosis(heavy)))
stopifnot(variance(kappa_distribution(0, 1, -0.5, 0)) == Inf,
          mean(kappa_distribution(0, 1, 0.6, -2)) == -Inf,
          variance(kappa_distribution(0, 1, 0.3, -2)) == Inf)
# Outside the covered range of parameters every function is NaN.
for (m in list(kappa_distribution(0, 1, 51, 0.5), kappa_distribution(0, 1, 0.1, 1e-301),
               kappa_distribution(0, 1e-301, 0.1, 0.5))) {
  stopifnot(is.nan(cdf(m, 0.5)), is.nan(quantile(m, 0.5)), is.nan(mean(m)), is.nan(variance(m)))
}

# Sampling is by inverse transform: the draws of two members from one stream
# are the quantiles of the same uniforms.
s <- kappa_distribution(-2, 3, 0.1, 0.5)
x <- draws(s, 20000, seed = 1338, stream = 4)
stopifnot(identical(x, draws(s, 20000, seed = 1338, stream = 4)),
          !identical(x, draws(s, 20000, seed = 1338, stream = 5)),
          all(x > s@lower_bound & x < s@upper_bound))
other <- kappa_distribution(1, 0.5, -0.1, -1)
near(quantile(other, cdf(s, x[1:200])), draws(other, 200, seed = 1338, stream = 4), 1e-9, 1e-9)
near_abs(mean(x), mean(s), 4 * sqrt(variance(s) / length(x)))
# The empirical distribution function is within the 0.1% point of the
# Kolmogorov statistic, 1.95 / sqrt(n).
n <- length(x)
f <- cdf(s, sort(x))
stopifnot(max((1:n) / n - f, f - (0:(n - 1)) / n) < 1.95 / sqrt(n))

# The document round trip.
k <- kappa_distribution(0.1 + 0.2, 1.5, -0.2, 0.5)
text <- dist_to_json(k)
stopifnot(grepl('"family":"kappa"', text, fixed = TRUE),
          grepl('"format_version":1', text, fixed = TRUE))
back <- dist_from_json(text)
stopifnot(identical(class(back), class(k)), identical(dist_to_json(back), text),
          back@xi == k@xi, back@alpha == k@alpha, back@k == k@k, back@h == k@h,
          mean(back) == mean(k), quantile(back, 0.9) == quantile(k, 0.9))
expect_error_like(dist_from_json(sub("1.5", "-1.5", text, fixed = TRUE)), "must be finite and positive")
# A kappa distribution without a lower end is saved and read too.
stopifnot(identical(class(dist_from_json(dist_to_json(g))), class(g)))

# It is a severity where its lower end is finite. From 732: a loss like any
# other.
p <- kappa_distribution(1000, 400, -0.1, 0.5)
stopifnot(p@lower_bound > 700)
near(lev(p, 1500) + stop_loss(p, 1500), mean(p), 1e-9)
near(layer(p, 500, 1000), lev(p, 1500) - lev(p, 1000), 1e-9)
stopifnot(lev(p, 700) == 700, lev(p, Inf) == mean(p))
window <- truncated_distribution(p, 800, 2000)
stopifnot(window@family == "kappa", mean(window) > 800, mean(window) < 2000)
m <- mixture_distribution(c(0.5, 0.5), list(p, gamma_distribution(2, 500)))
near(mean(m), 0.5 * mean(p) + 500, 1e-13)
stopifnot(mean(dist_from_json(dist_to_json(m))) == mean(m))
# From -3.94: lev() and stop_loss() are of the loss as it is, a layer
# attaches at zero or above, and a truncation refuses it.
stopifnot(lev(d, -10) == -10, layer(d, 2, -5) == layer(d, 2, 0))
near(lev(d, 1) + stop_loss(d, 1), mean(d), 1e-9)
expect_error_like(truncated_distribution(d, 0, 10), "needs a loss that is not negative")

# Without a lower end (h <= 0 with k >= 0) it is a distribution and not a
# severity: the Gumbel distribution, on the whole line.
stopifnot(g@lower_bound == -Inf, is.finite(mean(g)), is.finite(skewness(g)),
          length(draws(g, 10, seed = 1)) == 10)
stopifnot(is.nan(lev(g, 1)), is.nan(stop_loss(g, 1)), is.nan(layer(g, 1, 0.5)))
expect_error_like(mixture_distribution(1, list(g)), "a severity only where its support has a lower end")
expect_error_like(truncated_distribution(g, 0, 1), "a severity only where its support has a lower end")
# A shape above 1 is no severity either: the quadrature of the survival
# function does not resolve a power below 1 at an end of the support.
steep <- kappa_distribution(0, 1, 2, 1)
stopifnot(is.finite(mean(steep)), is.nan(lev(steep, 0.1)))
expect_error_like(mixture_distribution(1, list(steep)), "neither shape is above 1")
