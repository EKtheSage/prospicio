---
type: Finding
title: A quadrature of a survival function must be split where it jumps or bends, and the shape statistics take their moments about the lower end of the support
description: "Dist::skewness and Dist::excess_kurtosis of a severity without closed forms use the moments of Y = X - a, a the lower end of the support, with E[Y^3] and E[Y^4] from a quadrature of the survival function. The integral is taken piece by piece between the points of Severity::breaks (policy limits, a size-of-loss table's band averages, the ends of a mixture's components, a wrapped severity's own points), and stops at the rounding a severity states for its survival function (Severity::survival_rounding, a truncation window's). The unit tests hold the third and fourth raw moments of 120 sampled profiles with such points to 1e-11 and the two statistics to 1e-7, and to 1e-9 on fixed cases with closed forms (lognormal losses above 1000 under three limits have an excess kurtosis of 21.1818). A statistic in which a moment error of 1e-11 may leave more than 1e-6 is NaN."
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

Every fact here is asserted by a unit test of `prospicio-prob` that CI
runs (`shape::tests`, `severity::tests`, `truncated::tests`,
`target_fit::wrapped_tests`, and the tests of `affine`, `ogive`,
`piecewise_pareto`, `size_of_loss` and `mixture`), except the timings,
which were measured by hand in a release build and are marked so. Why
the split is needed (what the adaptive
rule does with a jump inside a panel) is in
`docs/design/distributions.md`.

* The third moment of a Pareto(100, 2) under limits of 150 and 300 by
  halves is `4.75e6` exactly (`E[min(X, L)^3] = 3 t² L - 2 t³` for alpha
  2). The integral from zero passes the threshold, where the survival
  function leaves 1, and the atom at 150; split at both it is right to
  `1e-13` (`the_moments_are_split_at_the_breaks`).
* `Severity::breaks()` lists the points: the finite limits of
  `PolicyLimits`, the band averages of a `SizeOfLoss`, the ends of a
  `Mixture`'s components, the thresholds of a `PiecewisePareto`, the
  boundaries of an `Ogive`, and a wrapped severity's own points and ends
  through `Truncated`, `Affine` and `PolicyLimits`. Each list is asserted,
  and so is a moment that needs it: a five-band size-of-loss table in the
  window `(100, 19000]` has the third and fourth moments of its four
  points inside to `1e-12` (the third was `0.66%` low across the atoms);
  `2 X + 100` over two Paretos mixed from 100 and 300 has its closed layer
  third moment from its lower end to `1e-12` (`6e-6` off without the
  inner points); an ogive with 18% of its claims between 1000 and 1001
  has its closed limited third moment at 3000 to `1e-12` (`1.2e-4` off
  without the boundaries). A piecewise Pareto's third moment by pieces
  holds to `1e-12` too, but there the quadrature was also right across
  the thresholds on the eight cases tried by hand (indices from 0 to 2000
  on pieces from 1 wide): its list is asserted, and its effect on a
  moment was not found. A
  `Grid` lists nothing (thousands of steps) and is integrated across
  under a wrapper. `survival_moment` integrates piece by piece between
  them and the ends of the support, and so do the first two moments of a
  `Truncated` on a window narrower than its lower end, which are
  integrated from the median: an exponential with mean 40 under two
  limits in the window `(1000, 1100]` keeps its closed mean and variance
  to `1e-12` over 126 pairs of limits and weights.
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
  candidate whose window keeps fewer than seven digits is infeasible. A
  window inside a window has the inner window's error over its own
  probability on top of its own: the window from 1000 to 1000.000001 is
  refused as one truncation and as two (inside the window from 1000 to
  1100), where the larger of the two bounds, `2.8e-14`, let through a
  standard deviation `2.8e-6` off.
* The survival function on a window, `(S(x) - S(upper)) / p`, has an
  error of about four units in the last place of `S(lower)` over `p`
  wherever the window lies (`Severity::survival_rounding`, zero for a
  severity that computes its survival function directly, passed on by
  `Affine`, `PolicyLimits`, `Mixture`, `Box` and `SeverityDist`). Below
  the inner median that is far more than the error of the distribution
  function, so the quantiles there are bisected on the distribution
  function: on `(0, 0.1]` under a lognormal(7, 1.2) the 90% quantile was
  `5e-4` off, and they now invert it to `1e-12`.
* `survival_moment` stops at that error, as the first two moments stop at
  `rounding()`: told an error of `4e-7` on a uniform loss whose survival
  function is `1e-7` off from point to point, the third moment takes less
  than a fiftieth of the evaluations. The floor is the error times the
  integral so far, which is the error's size for a loss spread over the
  window and less than it for one crowded at the lower end. The third and
  fourth moments of the density `1 / x` (a lognormal with an `sdlog` of
  `1e4` to `3e8`) on `(1000, 1100]` and `(200, 5000]` are within `1e-9`
  plus twice the rounding of their closed values
  `(b^k - a^k) / (k ln(b / a))`, and the statistics within `1e-6` or NaN.
  By hand: one skewness and excess kurtosis at an `sdlog` of `1e4` on
  `(1000, 1100]` took 150 ms and takes 0.3 ms.
* The shape statistics allow for twice that error in each moment, under
  any wrapper: a window `1e-6` wide at 1000 has no skewness alone, as the
  one component of a mixture, as one of two boxed components, or under a
  policy-limits band with no limit.
* `PolicyLimits` takes its variance as `E[X²] - E[X]²` about zero and
  loses about `2e-16 / cv²`. Over a window of width `w` at 1000 with half
  the policies capped at the middle, the loss is uniform to `1e-8` and
  its standard deviation is `w sqrt(15) / 16`; the computed one was
  `6.4e-6` off at `w = 0.01` and `3.3e-3` off at `1e-4`. A target fit
  takes the standard deviation and the coefficient of variation under
  policy limits as NaN when `2 eps (1.5 + 1 / cv²)` is above `1e-6`, with
  `cv` read at the limits (a shift over them changes the outer one), for
  every family: NaN from `w = 0.01` down, right to `1e-6` at `w = 1`.
* By hand, not asserted: a lognormal fitted to the mean and the skewness
  of its truth under `(1000, 1100]` takes 170 s, in about 500,000
  candidates at 0.3 ms, every start running to its limit of iterations;
  under `(1000, 2000]` it takes 2.7 s, and with the excess kurtosis under
  `(200, 5000]` 1.4 s. Before the quadratures stopped at the rounding the
  three were reported at 384 s, 13 s and 310 s under another load.
