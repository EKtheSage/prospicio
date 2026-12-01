### Reserving

- The completed triangle of a fit, in Rust: `completed(triangle, column)` on
  `ChainLadderFit`, `MackFit`, `ExpectedLossFit` and `CapeCodFit` returns a
  `CompletedTriangle`, the observed cumulative cells and the projected ones
  below the diagonal, each row ending at the fit's ultimate (with a tail at
  one more age); on an `OdpBootstrapFit` or `MackBootstrapFit` from
  `fit_with_cells`, `completed(triangle, column, levels)` also gives each
  projected cell's standard deviation and percentiles (5%, 50% and 95% by
  default). chainladder-python's `full_triangle_` is matched on GenIns and
  the CAS workers' compensation triangle. `Error` gains the variant
  `Completed` (breaking for an exhaustive match) (#1245, #1254).
- The completed triangle in Python and R: `CompletedTriangle` from
  `fit.completed(triangle, column)` (and `levels=` on the bootstraps), and
  R's `completed(fit, triangle)` returning a `completed_triangle`; each
  needs a fit of one segment. In Rust, `OdpBootstrapFits::completed` and
  `MackBootstrapFits::completed` (#1253, #1254).
