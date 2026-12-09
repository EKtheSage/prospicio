### Distributions and probability

- `fit_targets_wrapped` fits a lognormal, gamma, Weibull, Burr, Lomax,
  loglogistic or exponential severity under a fixed truncation, scale and
  shift or policy limits to statistics of the wrapped loss (the mean and a
  percentile of losses above a deductible and capped at a limit, say): the
  wrappers' terms are given and the family's parameters are fitted, and
  the fit reports the wrapped distribution, the fitted member of the family
  and the wrappers. Python `fit_targets(..., wrappers=[...])` with
  `TargetFit.inner` and `TargetFit.wrappers`; R
  `target_fit(..., wrappers = list(...))` with `inner` and `wrappers` in
  its result. A candidate under which a truncation's window holds less
  than about 1e-8 of the probability on its side of the median is not a
  fit, since the window then keeps too few digits (#1339).
- Every severity reports a skewness and an excess kurtosis:
  `Dist::skewness()` and `Dist::excess_kurtosis()`, Python `skewness()` and
  `excess_kurtosis()` on the distribution classes, R `skewness()` and
  `excess_kurtosis()`. The lognormal, gamma, Weibull, exponential, Burr and
  loglogistic use closed forms; a truncated or capped severity, a mixture
  and the other families go by their first four moments, with a quadrature
  of the survival function where a moment has no closed form. The value is
  NaN (`NA` in R) where the moment does not exist or cannot be given to
  1e-6. `Severity::fourth_moment()` joins `third_moment()`, and `Truncated`
  and `PolicyLimits` now have both, so `compound_moments` takes a truncated
  or a capped severity (#1339).
- `Severity::breaks()` lists the points inside a severity's support where
  its survival function jumps or bends (policy limits, the band averages
  of a size-of-loss table, the ends of a mixture's components, piecewise
  Pareto thresholds, an ogive's boundaries, and a wrapped severity's own
  points), empty by default, and
  the quadratures of a survival function are split there.
  `layer_third_moment` was wrong where its range held such a point: by
  2.6e-4 for a mixture of two Paretos from different thresholds, and by up
  to 4e-3 for a steep Pareto taken from below its threshold. So were the
  mean and the variance of a `Truncated` on a window narrower than its
  lower end over policy limits with a limit inside the window, by up to
  8e-4 (#1339).
- `Affine::third_moment()` is infinite, not NaN, when the inner third
  moment diverges and the shift is zero, and the third moment of a
  truncated Pareto keeps its digits as `alpha` nears 3 (#1339).
- The mean and the variance of a `Truncated` on a window that holds little
  of the inner probability no longer spend their quadrature on the
  rounding of the distribution function: one evaluation that took 50 to
  90 ms takes about 0.1 ms, to the same digits (#1339).
- `Severity::survival_rounding()` states the rounding error of a
  severity's survival function: zero by default, and for a `Truncated`
  four units in the last place of `S(lower)` over the window's
  probability, passed on by `Affine`, `PolicyLimits` and `Mixture`.
  `layer_third_moment` and the other moment quadratures stop at it, and
  the skewness and the excess kurtosis count it under any wrapper
  (#1339).
- `Truncated::quantile` above 50% on a window below the inner severity's
  median is bisected on the distribution function. It used the survival
  function, a difference of two values near 1 there: the 90% quantile of
  a lognormal(7, 1.2) truncated to (0, 0.1] was 5e-4 off (#1339).
