### Aggregate and reinsurance

- The economic scenario generator and the multi-year projection in R:
  `vasicek()`, `cir()`, `hull_white()`, `svensson()`, `esg_inflation()`,
  `superimposed_inflation()` and `esg()` with `esg_simulate()`, whose paths
  come back as matrices by path and step, and `underwriting_cycle()`,
  `dfa_projection()` and `run_projection()` with `projection_values()`,
  `ruin_probability()` and `capital_breach()`, as Python's
  `prospicio.esg` (#983).
