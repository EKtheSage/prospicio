### Models

- Logistic credibility likelihoods and predictive intervals (Morris 2026):
  `LogisticCredibility` now takes a family, the gamma (the default,
  unchanged), the Tweedie with a given power for loss ratios with zero
  years, or the Poisson or negative binomial on a count panel, with
  exposure as an offset and unit weights; dispersion constant or linear in
  log exposure; and a fit gives each row's plug-in predictive distribution,
  quantiles and interval, held-out coverage overall and by exposure band,
  and profile-likelihood intervals for any free parameter, with open
  infinite ends where the likelihood does not bound it. The
  likelihood-ratio test refuses count fits on different counts or
  calendar offsets and a free dispersion slope that no exposure
  identifies. Rust
  `prospicio_glm::logistic_credibility`, Python
  `prospicio.credibility.LogisticCredibility`, R `logistic_credibility()`,
  `logistic_credibility_predictive()`, `logistic_credibility_quantiles()`,
  `logistic_credibility_coverage()` and `logistic_credibility_profile()`
  (#1235).

### Fixes

- The Tweedie distribution with power near 2 (a Poisson mean above
  10 million expected claims, as at mean 1, dispersion 0.05 and power
  1.999999) gave a distribution and survival function of 0 and a quantile
  that never returned. Above a Poisson mean of 1,000 the mixture is now
  summed from its mode with saddle-point Poisson weights and the quantile
  is a root search from a bounded bracket; smaller means are unchanged.
  Rust `prospicio_prob::Tweedie`, Python `prospicio.distributions.Tweedie`,
  R `tweedie()` (#1235).
