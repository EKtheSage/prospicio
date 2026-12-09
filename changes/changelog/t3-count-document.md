### Distributions and probability

- A claim count saves and reloads as a versioned JSON document,
  `risk_rs.count_distribution`: `CountDist::to_json` and `CountDist::from_json`
  in `prospicio_prob::count_serial` for every count family (Poisson, negative
  binomial, binomial, logarithmic, zero-modified, mixed Poisson, compound
  Poisson and empirical, the zero-modified and compound ones nesting their
  inner count), numbers bit for bit and each count rebuilt through its
  validated constructor. A document nests at most 127 levels of JSON, the
  depth the reader takes (a chain of 127 nested counts, the innermost
  included, or of 126 when the innermost is a mixed Poisson or empirical
  count); `to_json` returns a `Result` and refuses a longer chain. Python
  `distributions.count_to_json` and `count_from_json`, and a `Count` now
  pickles; the R binding is #1325 (#1316).
