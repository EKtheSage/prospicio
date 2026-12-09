---
type: Finding
title: A severity's skewness and kurtosis by quadrature keep 1e-9 when the moments are taken about the lower end of the support
description: "Dist::skewness and Dist::excess_kurtosis of a severity without closed forms use the moments of Y = X - a, a the lower end of the support, with E[Y^3] and E[Y^4] from a quadrature of the survival function. The unit tests find the third and fourth raw moments of an exponential capped at 1.5, 4 and 30 means, and truncated to (50, 300], (0, 250] and (1000, 1100] at a mean of 100, within 1e-12 of their closed forms, and the two shape statistics within 1e-9. The moments are taken as right to 1e-11 and a statistic in which that may leave more than 1e-6 is NaN: an inverse Gaussian's skewness (3 cv) is returned down to a coefficient of variation of 5% and its excess kurtosis (15 cv^2) down to 12%, each within 1e-6."
tags: [prospicio-prob, severity, moments, skewness, kurtosis, quadrature, truncated, policy-limits]
status: stable
generated: { by: claude-code/local-session, at: 2026-12-09T12:00:00Z }
verified: { by: process:ci, at: 2026-12-09T12:00:00Z }
sources:
  - id: code
    resource: ../crates/prospicio-prob/src/shape.rs
    title: prospicio_prob::shape and its unit tests
  - id: validation
    resource: ../validation/tests/probability_wrapped_target_fit.rs
    title: capped and truncated exponentials against their closed moments
---

# Facts

* Closed references: an exponential with mean `theta` capped at `L` has
  `E[min(X, L)^k] = k theta^k g(k, L / theta)`, with
  `g(k, t) = (k - 1)! (1 - exp(-t) sum_{i<k} t^i / i!)`; truncated to
  `(a, a + w]`, `Y = X - a` has
  `E[Y^k] = theta^k g(k + 1, w / theta) / (1 - exp(-w / theta))`, since the
  exponential has no memory. The bracket in `g` cancels for a small `t`
  (at `t = 0.2` and `k = 4` it keeps 12 digits), so a reference built from
  it needs `t` of 1 or more.
* Both shape statistics are free of location, so the moments are taken of
  `Y = X - a`. A lognormal(7, 1.2) truncated to `(50000, 60000]` has a
  coefficient of variation of about 5% about zero and of more than 50%
  about its lower end. In a run by hand, the raw moments about zero of
  that window, from the normal distribution function, gave a skewness that
  differs in the 10th digit and a kurtosis that differs in the 9th; on the
  window `(1000000, 1001000]` they gave nothing.
* A central moment from raw moments with relative error `e` has an error of
  about `6 e / cv^3` in the skewness and `14 e / cv^4` in the kurtosis. With
  `e = 1e-11` and a tolerance of `1e-6` that is a coefficient of variation
  of `Y` of about 4% and 11%, below which the statistic is NaN.
* Existence is the family's own condition where it has one: a Pareto with
  `alpha` of 3.5 has a skewness and no kurtosis, also through a window that
  is open above and through a policy-limits band with no limit; a finite
  bound gives every moment.
* `PolicyLimits::quantile(0)` is the base severity's lower end, which is
  not the capped loss's when a limit lies below it. The route checks
  `E[(X - a)+] = E[X] - a` and takes the moments about zero when it fails.
* Measured by hand, not asserted by a test: one evaluation of both
  statistics takes about 0.2 ms for a truncated lognormal in an optimised
  build, and about a second on a window as narrow as
  `(10000000, 10000100]`, where the quadrature spends its budget on the
  rounding of the survival function.
