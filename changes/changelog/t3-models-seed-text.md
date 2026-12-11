### Models

- The Bayesian fit documents and the neural network fits write the random
  number seed as a string of its decimal digits, as the rule in
  `docs/architecture.md` ("Random number seeds in documents") asks, so a
  seed above 2^53 stays exact in a JavaScript `JSON.parse`. Their readers
  take that string (no sign, no leading zeros) or a JSON number that fits a
  `u64`. Each of these formats is now at format version 2:
  `risk_rs.posterior_draws`, `risk_rs.bayes_glm_fit`,
  `risk_rs.bayes_glmm_fit` (its sampler and both sets of draws),
  `risk_rs.cann_fit`, `risk_rs.attention_cann_fit` and
  `risk_rs.tabular_net_fit`. Version 1 documents still read; a build older
  than this one refuses a version 2 document (#1322, #1404).
