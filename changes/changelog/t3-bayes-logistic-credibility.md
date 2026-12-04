### Models

- Bayesian logistic credibility (Morris 2026): `BayesLogisticCredibility`
  samples the posterior of a logistic credibility model with NUTS, every
  chain starting at the MAP mode of the same unbounded model, with the
  paper's Listing 2 and sampler as a preset. Every sampled parameter needs
  a prior except the gamma's and Tweedie's log shape; a free negative
  binomial size needs a proper prior, and the MAP fit the chains start from
  must converge. A fit gives sampler diagnostics, parameter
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
- **Breaking:** `LogisticCredibilityPriors` has a new public field
  `log_shape_gamma`, and the `listing_2` logistic credibility priors now put brms's
  default `Gamma(0.01, 0.01)` prior on the shape `exp(log_shape)`, as the
  paper's Listing 2 does, so MAP fits with that preset move slightly (on
  Commercial Auto the log shape by -0.0015, `b_Z` by 0.0001) and their
  `log_prior` includes the term. The new `log_shape_gamma` prior (Rust
  `LogisticCredibilityPriors::set_log_shape_gamma`, a `log_shape_gamma`
  entry in Python's and R's priors) sets or clears it; a normal prior on
  `log_shape` replaces it (#1236, #1288).

### Fixes

- A logistic credibility fit now selects a converged optimizer start when its objective ties the best one within numerical precision. This allows the Bayesian fit to use that converged MAP solution (#1236, #1288).
