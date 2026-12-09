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
  its result (#1339).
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
