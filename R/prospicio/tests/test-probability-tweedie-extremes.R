# The Tweedie distribution where its Poisson-gamma mixture is extreme
# (issue #1235): gamma shapes near 2e12, subnormal totals, severity shapes
# near 1e9 and parameters whose sums are not computed. Reference values
# from validation/scripts/tweedie_extremes.py (mpmath, no prospicio).

source("R/prospicio/tests/helper.R")
library(prospicio)

# Power 1.5, shape-1 severities: F(1) = (1 + e^(-2 lambda) I0(2 lambda)) / 2,
# with e^(-z) I0(z) by its asymptotic series at z = 2 lambda >= 2e4 (base R's
# besselI gives 0 for arguments this large).
for (phi in c(2e-4, 1e-6, 1e-10, 1e-12)) {
  y <- tweedie(1, phi, 1.5)
  z <- 4 / phi
  i0e <- (1 + 1 / (8 * z) + 9 / (128 * z^2) + 225 / (3072 * z^3)) / sqrt(2 * pi * z)
  want <- 0.5 * (1 + i0e)
  near_abs(cdf(y, 1), want, 1e-14)
  near_abs(survival(y, 1), 1 - want, 1e-14)
}

# Dispersion 1e-12: the 95% interval, by Fourier inversion of the difference
# of Poissons (part 3); the old one held 88.71%.
y <- tweedie(1, 1e-12, 1.5)
near_abs(quantile(y, 0.025), 0.99999804003672582, 1e-14)
near_abs(quantile(y, 0.975), 1.0000019599646949, 1e-14)

# Subnormal totals at mean 1, dispersion 20, power 1.99999 (part 1).
y <- tweedie(1, 20, 1.99999)
near(vapply(c(1e-300, 1e-310, 1e-320, 5e-324), function(x) log_density(y, x), 0),
     c(653.2306984853394, 675.113100873779, 696.995777050302, 704.2307048308034), 1e-12)

# Severity shapes near 1e9 (part 2): the sum had overflowed to +Inf.
y <- tweedie(1, 0.0009090909100000001, 1.000000001)
near_abs(vapply(c(1.004, 1.005009090909091, 1.006), function(x) log_density(y, x), 0),
         c(-72437.75105418723, -108567.86251081255, -72276.30111894867), 1e-7)

# 1e17 claims of shape 1e13: constructs with its moments; the distribution
# function is NaN and the quantile an error.
y <- tweedie(1, 1e-17, 1.0000000000001)
near(variance(y), 1e-17, 1e-14)
stopifnot(is.nan(cdf(y, 1)))
expect_error_like(quantile(y, 0.5), "double precision")

# Severity shape 1e7 (part 4, 90-digit sums).
y <- tweedie(1, 1e-9, 1.0000001)
want <- c(4.4425777126742918, 9.4426943851851995, -10.556072404672399)
got <- vapply(c(0.9999, 1, 1.0002), function(x) log_density(y, x), 0)
stopifnot(all(abs(got - want) <= 1e-6 + 1e-12 * abs(want)))

# Gamma shapes near 1e30: the density is not determined by the doubles
# (a 90-digit sum gives +19.80 at 1; the old value was -1621.8), so NaN;
# the distribution's boundaries stay exact.
y <- tweedie(1, 1e-18, 1.0000000000001)
stopifnot(is.nan(log_density(y, 1)))
stopifnot(cdf(y, Inf) == 1, survival(y, Inf) == 0)
stopifnot(layer(y, Inf, 0) == 1, layer(y, 0, 2) == 0)
near(layer_variance(y, Inf, 0), 1e-18, 1e-14)

# mu^p overflows or underflows while phi mu^p is a double.
y <- tweedie(1e160, 1e-160, 1.95)
near(variance(y), 1e152, 1e-13)
near(layer_variance(y, Inf, 0), 1e152, 1e-13)
stopifnot(layer_second_moment(y, Inf, 0) == Inf)
y <- tweedie(1e-200, 1e150, 1.75)
near(variance(y), 1e-200, 1e-13)
near(layer_second_moment(y, Inf, 0), 1e-200, 1e-13)

# k3 = phi^2 p mu^(2p - 1) = 1.5e160; P(Y = 0) rounds to 1.
y <- tweedie(1e-100, 1e180, 1.5)
near(layer_third_moment(y, Inf, 0), 1.5e160, 1e-13)
stopifnot(cdf(y, 0) == 1, quantile(y, 1 - 2^-53) == 0, quantile(y, 1) == Inf)

# The gamma scale with the smallest subnormal dispersion.
y <- tweedie(1e300, 5e-324, 1.5)
near(y@severity@scale, 2.4703282292062327e-174, 1e-14)
stopifnot(y@lambda == Inf)

# The gamma scale near the subnormal midpoints, in units of the smallest
# subnormal, for the means just below, at and just above 1 (0: refused).
u <- 2^-1074
means <- c(1 - 2^-53, 1, 1 + 2^-52)
for (case in list(list(1, 1.5, 1, c(0, 0, 1)), list(3, 1.5, 1, c(1, 2, 2)), list(5, 1.5, 1, c(2, 2, 3)),
                  list(1, 1.5, 225, c(7, 8, 8)), list(1, 1.25, 1296, c(1, 2, 2)),
                  list(1, 1.25, 10000, c(2, 2, 3)))) {
  mid <- case[[3]]
  e <- 2^(floor(log2(mid)) - 52)
  means <- c(mid - if (mid == 2^floor(log2(mid))) e / 2 else e, mid, mid + e)
  for (j in 1:3) {
    if (case[[4]][j] == 0) {
      expect_error_like(tweedie(means[j], case[[1]] * u, case[[2]]), "scale")
    } else {
      stopifnot(tweedie(means[j], case[[1]] * u, case[[2]])@severity@scale == case[[4]][j] * u)
    }
  }
}

# Products more than one midpoint from their double-double value: p - 1 =
# 33/64 for the scale, and a held-out variance (exact rational arithmetic and
# 100-digit mpmath).
from_bits <- function(hex) {
  readBin(as.raw(strtoi(substring(hex, seq(1, 15, 2), seq(2, 16, 2)), 16L)), "double", n = 1, size = 8, endian = "big")
}
y <- tweedie(from_bits("49384f03e93ff9f5"), 9 * u, 1.515625)
stopifnot(y@severity@scale == from_bits("01bc999d82c41fe7"))
y <- tweedie(from_bits("047e0e209bf04fc0"), from_bits("7c9ad04b1b855328"), 1.734375)
stopifnot(variance(y) == from_bits("1582588a180400a9"))
