### Distributions and probability

- A grid can start below zero. Rust, Python and R preserve its origin when
  rounding, transforming or saving a distribution. Tail averages and
  ledger inputs use the signed amounts. Joint grids keep both marginal
  origins (#1368, PR #1458).
- **Breaking (Rust)**. `DiscretizationReport` now includes
  `lower_tail_mass`. Callers constructing reports must supply it. A
  `signed_grid` document requires a reader that supports negative origins.
  Existing zero-origin documents keep the same format.
