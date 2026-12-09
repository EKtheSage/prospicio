### Distributions and probability

- R bindings for the fit to target statistics and for the saved documents of
  claim counts and copulas: `target_fit()` fits a lognormal, gamma, Weibull,
  Burr, Lomax, loglogistic or exponential severity to a mean, standard
  deviation, coefficient of variation, skewness, excess kurtosis or
  quantiles, each with a weight, and returns the distribution, a table of
  each target's fitted value and relative error, and the fitted
  distribution's statistics; `count_to_json()` and `count_from_json()` save
  and reload any claim count, and `copula_to_json()` and
  `copula_from_json()` a Gaussian, Student t, Archimedean or nested
  Archimedean copula, numbers bit for bit (#1325).
