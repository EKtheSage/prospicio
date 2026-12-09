---
type: Finding
title: A quadrature of a survival function must be split where it jumps or bends, and the shape statistics take their moments about the lower end of the support
description: "Dist::skewness and Dist::excess_kurtosis of a severity without closed forms use the moments of Y = X - a, a the lower end of the support, with E[Y^3] and E[Y^4] from a quadrature of the survival function. The integral is taken piece by piece between the points of Severity::breaks (policy limits, the ends of a mixture's components, a wrapped severity's own points), since an adaptive Gauss-Legendre rule cannot see an atom that lies beyond a panel's outermost nodes. The unit tests hold the third and fourth raw moments of 120 sampled profiles with such points to 1e-11 and the two statistics to 1e-7, and to 1e-9 on fixed cases with closed forms (lognormal losses above 1000 under three limits have an excess kurtosis of 21.1818). A statistic in which a moment error of 1e-11 may leave more than 1e-6 is NaN."
tags: [prospicio-prob, severity, moments, skewness, kurtosis, quadrature, truncated, policy-limits, mixture]
status: stable
generated: { by: claude-code/local-session, at: 2026-12-09T12:00:00Z }
verified: { by: process:ci, at: 2026-12-09T20:00:00Z }
sources:
  - id: code
    resource: ../crates/prospicio-prob/src/shape.rs
    title: prospicio_prob::shape and its unit tests
  - id: quadrature
    resource: ../crates/prospicio-prob/src/severity.rs
    title: survival_moment, Severity::breaks and decaying_noisy, with their unit tests
  - id: validation
    resource: ../validation/tests/probability_wrapped_target_fit.rs
    title: capped and truncated exponentials against their closed moments
---

# Facts

Each number here is asserted by a unit test of `prospicio-prob` that CI
runs (`shape::tests`, `severity::tests`, `truncated::tests`,
`target_fit::wrapped_tests`); the two remarks on the adaptive rule and on
`decaying` are read from the code.

* The third moment of a Pareto(100, 2) under limits of 150 and 300 by
  halves is `4.75e6` exactly (`E[min(X, L)^3] = 3 t² L - 2 t³` for alpha
  2). The integral from zero passes the threshold, where the survival
  function leaves 1, and the atom at 150; split at both it is right to
  `1e-13` (`the_moments_are_split_at_the_breaks`). The reason for the
  split, which no test states: an adaptive rule that accepts a panel when
  the 8-point Gauss-Legendre estimate on the whole agrees with the sum on
  its two halves does so on a panel with a jump beyond its outermost
  nodes.
* `Severity::breaks()` lists the points: the finite limits of
  `PolicyLimits`, the ends of a `Mixture`'s components, the thresholds of a
  `PiecewisePareto`, the boundaries of an `Ogive`, and a wrapped
  severity's own points and ends through `Truncated`, `Affine` and
  `PolicyLimits`. `survival_moment` integrates piece by piece between
  them and the ends of the support. (`decaying` drops a cut within a
  sixteenth of a panel's span from its edge, so passing the points as
  `cuts` would not keep them out of the panels.)
* Closed references with such points, each agreeing to `1e-9` in the
  skewness and the excess kurtosis: lognormal losses above `a` under limits
  `L > a`, from `E[X^k; a < X <= L] = exp(k mu + k² sigma² / 2) (Phi(z(L) - k sigma) - Phi(z(a) - k sigma))`
  plus `L^k Phi(-z(L))`, over `Phi(-z(a))`, with `z(x) = (ln x - mu) / sigma`
  (the excess kurtosis of the three-limit case is 21.181756346685); a
  Pareto under limits, from `E[min(X, L)^k] = t^k (1 + k ((L / t)^(k - alpha) - 1) / (k - alpha))`;
  two Paretos mixed, from `alpha t^k / (alpha - k)` by weight; a Pareto in
  a window `(0, T]` that opens below its threshold.
* The closed central moments about zero lose about `2e-16 / cv^4` to
  cancellation, so a reference for a Pareto with index 140.5 cut at 1.5
  thresholds (a coefficient of variation of 0.7%) is good to `1e-7` only,
  and the sampled profiles are compared at `1e-7`.
* Closed references without such points: an exponential with mean `theta`
  capped at `L` has `E[min(X, L)^k] = k theta^k g(k, L / theta)`, with
  `g(k, t) = (k - 1)! (1 - exp(-t) sum_{i<k} t^i / i!)`; truncated to
  `(a, a + w]`, `Y = X - a` has
  `E[Y^k] = theta^k g(k + 1, w / theta) / (1 - exp(-w / theta))`, since the
  exponential has no memory. The tests keep `t` at 1 or more, where the
  bracket in `g` does not cancel. The raw moments agree to `1e-12` and the
  statistics to `1e-9`.
* A central moment from raw moments with relative error `e` has an error of
  about `6 e / cv^3` in the skewness and `14 e / cv^4` in the kurtosis. With
  `e = 1e-11` and a tolerance of `1e-6` that is a coefficient of variation
  of `Y` of about 4% and 11%, below which the statistic is NaN: an inverse
  Gaussian's skewness (`3 cv`) is returned down to a coefficient of
  variation of 5% and its excess kurtosis (`15 cv²`) down to 12%, each
  within `1e-6`.
* Existence is the family's own condition where it has one: a Pareto with
  `alpha` of 3.5 has a skewness and no kurtosis, also through a window that
  is open above and through a policy-limits band with no limit; a finite
  bound gives every moment.
* `PolicyLimits::quantile(0)` is the base severity's lower end, which is
  not the capped loss's when a limit lies below it. Whether a point is the
  lower end is tested in probability (`F` just below it exactly zero). A
  test in money (`E[(X - a)+] = E[X] - a` to `1e-9` of the mean) passes one
  policy in `10^10` with a limit of 1 under losses in `(1000, 1010]`, which
  changes the excess kurtosis by 2.
* On a window `(lower, upper]` the distribution function is a difference
  of two of the inner severity's values, so its error is about one unit in
  their last place over the window's probability (`Truncated::rounding`).
  A quadrature told that error stops at it: on `exp(-u)` with an error of
  `1e-7` it takes less than a fiftieth of the evaluations of one that
  halves its panels to resolve the error. A lognormal on a window `1e-5`
  wide at 1000 has no skewness for that reason alone, and a target-fit
  candidate whose window keeps fewer than seven digits is infeasible.
