### Models

- Logistic credibility with temporal decay, the joint gamma fit (Morris
  2026): `LogisticCredibility` fits the credibility weight, the decay of the
  account's experience and the complement in one exposure-weighted gamma
  likelihood, by maximum likelihood or MAP with the paper's prior presets,
  with arithmetic or geometric blends, scalar, continuous or banded decay,
  account-clustered sandwich errors, likelihood-ratio tests, exact rolling
  Bühlmann–Straub nesting, per-account components, effective lookback and
  new-account prediction. Rust `prospicio_glm::logistic_credibility`, Python
  `prospicio.credibility.LogisticCredibility`, R `logistic_credibility()`
  (#1234).
