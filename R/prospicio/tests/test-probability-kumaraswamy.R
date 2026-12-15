library(prospicio)
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

# kumaraswamy_distribution(): a bounded severity with a closed distribution
# function and quantile (#1337), against its closed forms and against
# beta_distribution() where they are the same distribution; the twin of
# python/tests/test_probability_kumaraswamy.py.

# Construction and the parameters. The scale defaults to 1, as the beta's.
d <- kumaraswamy_distribution(2, 3, 10)
stopifnot(d@a == 2, d@b == 3, d@scale == 10, kumaraswamy_distribution(2, 3)@scale == 1)
stopifnot(identical(capture.output(print(d)), "<kumaraswamy_distribution> a = 2, b = 3, scale = 10"))
stopifnot(S7::S7_inherits(d, distribution))
for (bad in list(c(0, 1, 1), c(1, -2, 1), c(1, 1, 0), c(NaN, 1, 1), c(1, Inf, 1))) {
  expect_error_like(kumaraswamy_distribution(bad[1], bad[2], bad[3]), "must be finite and positive")
}

# The distribution function and the quantile are closed. Shapes 2 and 3 on
# [0, 10]: z = (x / 10)^2 and F = 1 - (1 - z)^3, so at x = 5, z = 1/4 and
# F = 37/64; the median has 1 - z = 2^(-1/3).
near(cdf(d, 5), 37 / 64, 1e-14)
near(survival(d, 5), 27 / 64, 1e-14)
near(quantile(d, 37 / 64), 5, 1e-13)
near(quantile(d, 0.5), 10 * sqrt(1 - 0.5^(1 / 3)), 1e-13)
stopifnot(identical(quantile(d, c(0, 1)), c(0, 10)), identical(cdf(d, c(-1, 10, 11)), c(0, 1, 1)))
stopifnot(identical(VaR(d, 0.5), quantile(d, 0.5)))
x <- c(1e-6, 3, 400, 1900)
for (shapes in list(c(0.2, 0.5), c(0.7, 40), c(7, 0.3), c(50, 2))) {
  k <- kumaraswamy_distribution(shapes[1], shapes[2], 2500)
  near(survival(k, x), (1 - (x / 2500)^shapes[1])^shapes[2], 1e-11)
  near_abs(cdf(k, x) + survival(k, x), 1, 1e-14)
}
expect_error_like(quantile(d, 1.5), "is not in [0, 1]")

# The moments are scale^k b B(1 + k/a, b): E[X] = 30 B(3/2, 3) = 32/7 and
# E[X^2] = 300 B(2, 3) = 25.
near(mean(d), 32 / 7, 1e-13)
near(variance(d), 25 - (32 / 7)^2, 1e-12)
for (shapes in list(c(0.3, 4), c(0.7, 1.5), c(5, 0.8), c(12, 9))) {
  a <- shapes[1]
  b <- shapes[2]
  k <- kumaraswamy_distribution(a, b, 10)
  moment <- function(j) 10^j * b * beta(1 + j / a, b)
  near(mean(k), moment(1), 1e-12)
  near(variance(k), moment(2) - moment(1)^2, 1e-10)
}
# Uniform on [0, 10]: skewness 0 and excess kurtosis -6/5.
uniform <- kumaraswamy_distribution(1, 1, 10)
near_abs(skewness(uniform), 0, 1e-12)
near_abs(excess_kurtosis(uniform), -1.2, 1e-12)

# a = 1 is the beta with shapes 1 and b; b = 1 is the power distribution, the
# beta with shapes a and 1.
for (shape in c(0.3, 1, 2.5, 40)) {
  pairs <- list(
    list(kumaraswamy_distribution(1, shape, 400), beta_distribution(1, shape, 400)),
    list(kumaraswamy_distribution(shape, 1, 400), beta_distribution(shape, 1, 400))
  )
  for (pair in pairs) {
    k <- pair[[1]]
    bt <- pair[[2]]
    at <- c(2, 40, 150, 320)
    near(cdf(k, at), cdf(bt, at), 1e-10)
    near(lev(k, at), lev(bt, at), 1e-10)
    near(quantile(k, c(0.01, 0.5, 0.999)), quantile(bt, c(0.01, 0.5, 0.999)), 1e-10)
    near(mean(k), mean(bt), 1e-10)
    near(variance(k), variance(bt), 1e-10)
    near(layer(k, 80, 120), layer(bt, 80, 120), 1e-10)
  }
}

# Limited expected values and layers. The power distribution
# F(x) = (x / scale)^a has E[min(X, u)] = u - u^(a+1) / ((a + 1) scale^a).
power <- kumaraswamy_distribution(3, 1, 400)
near(lev(power, 100), 100 - 100^4 / (4 * 400^3), 1e-13)
k <- kumaraswamy_distribution(0.7, 1.5, 400)
u <- c(1, 60, 250, 399)
near(lev(k, u) + stop_loss(k, u), mean(k), 1e-12)
near(layer(k, 100, 50), lev(k, 150) - lev(k, 50), 1e-12)
stopifnot(lev(k, 400) == mean(k), layer(k, 10, 400) == 0)
near(layer_variance(k, 100, 50), layer_second_moment(k, 100, 50) - layer(k, 100, 50)^2, 1e-12)
# With a = 1 the expected excess over u is scale (1 - u/scale)^(b+1) / (b+1).
near(stop_loss(kumaraswamy_distribution(1, 40, 400), 396), 400 * 0.01^41 / 41, 1e-12)

# Sampling is by inverse transform: the draws of two members from one stream
# are the quantiles of the same uniforms.
x <- draws(d, 20000, seed = 1337, stream = 4)
stopifnot(identical(x, draws(d, 20000, seed = 1337, stream = 4)),
          !identical(x, draws(d, 20000, seed = 1337, stream = 5)),
          all(x > 0 & x < 10))
other <- kumaraswamy_distribution(0.7, 1.5, 3)
near(quantile(other, cdf(d, x[1:200])), draws(other, 200, seed = 1337, stream = 4), 1e-9)
near(mean(x), mean(d), 0.01)
# The empirical distribution function is within the 0.1% point of the
# Kolmogorov statistic, 1.95 / sqrt(n).
n <- length(x)
f <- cdf(d, sort(x))
stopifnot(max((1:n) / n - f, f - (0:(n - 1)) / n) < 1.95 / sqrt(n))

# The document round trip.
k <- kumaraswamy_distribution(0.1 + 0.2, 3.5, 5000)
text <- dist_to_json(k)
stopifnot(grepl('"family":"kumaraswamy"', text, fixed = TRUE),
          grepl('"format_version":1', text, fixed = TRUE))
back <- dist_from_json(text)
stopifnot(identical(class(back), class(k)), identical(dist_to_json(back), text),
          back@a == k@a, back@b == k@b, back@scale == k@scale,
          mean(back) == mean(k), quantile(back, 0.9) == quantile(k, 0.9))
expect_error_like(dist_from_json(sub("3.5", "-3.5", text, fixed = TRUE)), "must be finite and positive")

# It goes wherever a severity does.
window <- truncated_distribution(d, 2, 8)
stopifnot(cdf(window, 8) == 1, window@family == "kumaraswamy")
m <- mixture_distribution(c(0.5, 0.5), list(d, beta_distribution(2, 3, 10)))
near(mean(m), 0.5 * mean(d) + 0.5 * 4, 1e-13)
stopifnot(mean(dist_from_json(dist_to_json(m))) == mean(m))
