### Models

- Bayesian logistic credibility (Morris 2026): `BayesLogisticCredibility`
  samples the posterior of a logistic credibility model with NUTS, every
  chain starting at the MAP mode of the same unbounded model, with the
  paper's Listing 2 and sampler as a preset. Every sampled parameter needs
  a prior except the log shape. A fit gives sampler diagnostics, parameter
  and decay-rate intervals, each account's posterior of `Z`, the decay rate
  and the rate, the conservative rate `R*(q)`, the joint posterior
  predictive, posterior predictive intervals and held-out coverage, PSIS-LOO
  on the weighted pointwise log-likelihood and the ELPD comparison of two
  fits. Rust `prospicio_bayes::credibility::BayesLogisticCredibility`
  (and `prospicio_glm::logistic_credibility::LogisticCredibilityPosterior`,
  `LogisticCredibility::posterior`), Python
  `prospicio.credibility.BayesLogisticCredibility`, R
  `bayes_logistic_credibility()`, `bayes_logistic_credibility_paper()` and
  the `bayes_logistic_credibility_*()` functions (#1236).
