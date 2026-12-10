### Breaking changes

- R: `provenance()` returns the random number seed as a character string
  (`"42"`, or `NULL` without one), exact for every 64-bit value where a
  double was exact only below 2^53, and `parameters`, `samplers` and
  `versions` as data frames with character columns `name` and `value`,
  one row per pair, where they were named lists, so two parameters of the
  same name are both kept. Read a parameter with
  `p$parameters$value[p$parameters$name == "copula"]` (#1321).

### Distributions and probability

- `Provenance::to_json` and `Provenance::from_json` save the provenance
  record as a JSON document of its own (`risk_rs.provenance`, version 1),
  to keep apart from the draws: the object the predictive distribution
  document nests, with `format` and `format_version` added. Python:
  `PredictiveDistribution.provenance_to_json()` and
  `provenance_from_json()`, which returns the dict `provenance()` returns;
  R: `provenance_to_json()` and `provenance_from_json()` (#1321).
