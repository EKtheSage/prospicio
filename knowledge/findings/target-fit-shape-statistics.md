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
---

# Facts

* Raw moments at the crate's parameters: gamma `theta^k G(a + k) / G(a)`,
  Weibull `theta^k G(1 + k / shape)`, exponential `k! theta^k`, Burr
  `theta^k G(1 + k / gamma) G(alpha - k / gamma) / G(alpha)` for
  `k < alpha gamma`, loglogistic `theta^k (pi k / s) / sin(pi k / s)` for
  `k < s`, lognormal `exp(k meanlog + k^2 sdlog^2 / 2)`.
* The shape statistics are free of scale; the raw-to-central formulas
  lose digits when the coefficient of variation is large, which the fit
  tolerates since it compares relative errors.
* `fit_targets` gives a candidate whose targeted statistic does not exist
  a NaN objective, which the Nelder-Mead helper reads as `+inf`, and lifts
  the shape parameters of its built starts so that the highest targeted
  moment exists.
