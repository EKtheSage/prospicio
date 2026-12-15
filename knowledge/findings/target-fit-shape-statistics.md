---
type: Finding
title: The body families' skewness and excess kurtosis exist only below a moment order set by the shape
description: "In the crate's parameterisation a moment E[X^k] exists for every k in the gamma, Weibull, lognormal and exponential, for k < alpha * gamma in the Burr (S = (1 + (x/theta)^gamma)^-alpha, the Lomax being gamma = 1), and for k < shape in the loglogistic. The skewness needs k = 3 and the excess kurtosis k = 4, so a fit to a skewness or a kurtosis target is infeasible where alpha * gamma, alpha or the shape is at most 3 or 4. The lognormal's are (w + 2) sqrt(w - 1) and w^4 + 2 w^3 + 3 w^2 - 6 with w = exp(sdlog^2), the gamma's 2 / sqrt(shape) and 6 / shape, the Lomax's 2 (1 + a) / (a - 3) sqrt((a - 2) / a) and 6 (a^3 + a^2 - 6 a - 2) / (a (a - 3) (a - 4)); the unit tests check the raw-moment route against each."
tags: [prospicio-prob, severity, moments, skewness, kurtosis, target-fit]
status: stable
generated: { by: claude-code/local-session, at: 2026-12-08T12:00:00Z }
verified: { by: process:ci, at: 2026-12-08T12:00:00Z }
sources:
  - id: code
    resource: ../crates/prospicio-prob/src/target_fit.rs
    title: prospicio_prob::target_fit and its unit tests
  - id: shape
    resource: ../crates/prospicio-prob/src/shape.rs
    title: prospicio_prob::shape, where the closed forms and their rounding bound live since #1339
---

# Facts

* Raw moments at the crate's parameters: gamma `theta^k G(a + k) / G(a)`,
  Weibull `theta^k G(1 + k / shape)`, exponential `k! theta^k`, Burr
  `theta^k G(1 + k / gamma) G(alpha - k / gamma) / G(alpha)` for
  `k < alpha gamma`, loglogistic `theta^k (pi k / s) / sin(pi k / s)` for
  `k < s`, lognormal `exp(k meanlog + k^2 sdlog^2 / 2)`.
* The shape statistics are free of scale. The raw-to-central formulas
  lose digits when the coefficient of variation is small, where a central
  moment is a small difference of large terms: before the fit guarded
  them, a Weibull with shape 1e4 gave an excess kurtosis of 1.93 against
  2.40, a loglogistic with shape 1e4 gave 1.51 against 1.20, and a gamma
  with shape 1e6 gave -1862 against 6e-6. The gamma now uses its closed
  forms and the lognormal `exp(sdlog^2) - 1` through `exp_m1`.
* A Burr's or a Lomax's moment takes `ln G(alpha - k / gamma) - ln G(alpha)`,
  which loses digits in proportion to `ln G(alpha)`: at alpha 1e13 the
  coefficient of variation of a Lomax came out 0.994 against 1 and the
  skewness 2.197 against 2, in this module and in the crate's own
  `Burr::mean` and `variance`.
* `fit_targets` bounds each statistic's rounding error from the sizes of
  the terms it sums (two units in the last place per moment, times
  `ln G(alpha)` for the Burr) and returns NaN where the bound is above
  1e-6. That is an excess kurtosis below a coefficient of variation of
  about 0.8% (a Weibull shape above about 180, a loglogistic shape above
  about 210), a skewness below about 0.1%, a standard deviation below
  about 0.002%, and any moment of a Burr or a Lomax with alpha above about
  1e8. In a comparison run by hand with 80-digit arithmetic (mpmath, not
  a CI test) over Weibull and loglogistic shapes 5 to 3e8 and Burr alpha
  0.5 to 1e9 by gamma 0.5 to 1e5, every statistic that was not NaN was
  within 2.5e-7; the unit tests check the Lomax against its closed forms
  and the Weibull and the loglogistic against their large-shape limits.
* The large-shape limits the unit tests use: a Weibull's skewness tends to
  `-12 sqrt(6) zeta(3) / pi^3 = -1.1395` and its excess kurtosis to 2.4
  (minus a Gumbel), a loglogistic's to 0 and 1.2 (a logistic).
* A relative squared error flattens as a statistic tends to 0. With targets
  that no member of the family meets, the simplex can therefore give up a
  target it could meet: a Lomax asked for mean 4416, coefficient of
  variation 3.1 and skewness 0.99 ends with a mean near 0 and an objective
  of 2.50, against an infimum of 1.50 with the mean met.
* Since #1339 the closed forms, the raw moments and the rounding bound are
  in the private module `prospicio_prob::shape`, behind `Dist::skewness`
  and `Dist::excess_kurtosis`, and `fit_targets` reads them there: the two
  agree bit for bit, NaN included. The other severities' route is
  [the quadrature one](/findings/shape-statistics-by-quadrature.md).
* `fit_targets` gives a candidate whose targeted statistic does not exist
  a NaN objective, which the Nelder-Mead helper reads as `+inf`, and lifts
  the shape parameters of its built starts so that the highest targeted
  moment exists.
