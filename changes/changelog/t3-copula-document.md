### Distributions and probability

- A copula saves and reloads as a versioned JSON document,
  `risk_rs.copula`: `AnyCopula::to_json` and `AnyCopula::from_json` in
  `prospicio_prob::copula_serial` (and a `to_json` on each of
  `GaussianCopula`, `StudentTCopula`, `ArchimedeanCopula` and
  `NestedArchimedeanCopula`). The Gaussian and Student t copulas save their
  Cholesky factor, so the reload draws the same numbers bit for bit; a
  hand-written document may give a `correlation` matrix instead. A nested
  tree is saved to 63 levels (the nodes from the root to the deepest
  node), the depth the JSON reader takes; `to_json` refuses a deeper one. Python
  `to_json()` on each copula class and `risk.copula_from_json`; the R
  binding is #1325 and vine copulas are #1318 (#1317).
