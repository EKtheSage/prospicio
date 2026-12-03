### Models

- Logistic credibility likelihoods and predictive intervals (Morris 2026):
  `LogisticCredibility` now takes a family, the gamma (the default,
  unchanged), the Tweedie with a given power for loss ratios with zero
  years, or the Poisson or negative binomial on a count panel, with
  exposure as an offset and unit weights; dispersion constant or linear in
  log exposure; and a fit gives each row's plug-in predictive distribution,
  quantiles and interval, held-out coverage overall and by exposure band,
  and profile-likelihood intervals for the decay. Rust
  `prospicio_glm::logistic_credibility`, Python
  `prospicio.credibility.LogisticCredibility`, R `logistic_credibility()`,
  `logistic_credibility_predictive()`, `logistic_credibility_quantiles()`,
  `logistic_credibility_coverage()` and `logistic_credibility_profile()`
  (#1235).
