### Distributions and probability

- `fit_targets` fits a lognormal, gamma, Weibull, Burr, Lomax, loglogistic or
  exponential severity to target statistics, for when there are summary
  figures and no data: a mean, standard deviation, coefficient of variation,
  skewness, excess kurtosis or quantiles, each with a weight. The fit
  minimises the weighted squared relative error and reports each statistic's
  fitted value and error; a statistic that rounding would spoil is NaN.
  Python `distributions.fit_targets` and `TargetFit`;
  the R binding is #1325 (#1315).
