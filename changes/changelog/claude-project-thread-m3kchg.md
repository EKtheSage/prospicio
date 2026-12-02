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
- The ODP and Mack bootstraps keep each projected cell's mean, standard
  deviation and percentiles by default, without the draws, so
  `completed(triangle, column)` works on a plain `fit`: `cell_levels` on
  `OdpBootstrap` and `MackBootstrap` (Rust, Python and R's
  `odp_bootstrap()` and `mack_bootstrap()`) sets the levels, 5%, 50% and
  95% by default, and an empty list turns the summaries off. The reserves
  are the same, bit for bit; a fit takes longer and holds the cells while
  it runs (on a 40 x 40 quarterly triangle at 10,000 simulations, about
  0.25 s and 60 MB more). The summaries are saved in the fit's JSON. The
  new public fields `cell_levels`, `cell_summary` and `cell_summaries` break
  a struct literal without `..Default::default()` (#1246).
- `BayesOdp` gives a completed triangle: `completed(triangle, column,
  levels)` on `BayesOdpFit` and `BayesOdpFits` (one segment), each
  projected cell's mean, standard deviation and percentiles over the
  posterior predictive simulations, kept at `cell_levels` (5%, 50% and 95%
  by default) without the draws. `fit_with_cells` and
  `fit_segments_with_cells` keep every future cell's draws in `cells`;
  Python's `fit(..., cells=True)` and R's `bayes_odp(cells = TRUE)`. The
  reserves are the same, bit for bit. New public fields `cell_levels`,
  `cells`, `cell_summary` and `cell_summaries` break a struct literal
  without `..Default::default()` (#1247).
- `BayesBf` gives a completed triangle as `BayesOdp` does: `cell_levels`,
  `fit_with_cells` and `completed` on `BayesBfFit`; Python's
  `BayesBf(cell_levels=...)` and `fit(..., cells=True)`, R's
  `bayes_bf(cells = TRUE, cell_levels = ...)`. New public fields
  `cell_levels`, `cells` and `cell_summary` (#1247).
- `BayesBfNormalised` gives a completed triangle as `BayesOdp` does:
  `cell_levels`, `fit_with_cells` (with an optional pattern prior) and
  `completed` on `BayesBfNormalisedFit`; Python's `fit(..., cells=True)`
  and R's `bayes_bf_normalised(cells = TRUE)`. New public fields
  `cell_levels`, `cells` and `cell_summary` (#1247).
- `HierarchicalBf` gives a completed triangle per program:
  `cell_levels`, `fit_with_cells`, `cell_summary` on each program, `cells`
  and `completed` on `HierarchicalBfFit`, a thin program's rows running to
  the panel's last age. Python's `HierarchicalBf(cell_levels=...)`,
  `fit(..., cells=True)` and `completed(triangle, column, program=...)`;
  R's `bayes_hierarchical_bf(cells = TRUE, cell_levels = ...)` and
  `completed(fit, triangle, column, program = ...)`. New public fields
  `cell_levels`, `cells` and `cell_summary` (#1247).
- Meyers' CRC, CSR and CAY give a completed triangle: the models draw
  only each origin's ultimate, so a simulation's reserve is spread over
  the origin's future ages along its posterior draw's pattern.
  `cell_levels`, `fit_with_cells`, `fit_segments_with_cells` and
  `completed` on `MeyersFit` and `MeyersFits`; Python's
  `Meyers(cell_levels=...)` and `fit(..., cells=True)`; R's
  `meyers(cells = TRUE, cell_levels = ...)` and `meyers_segments()`. New
  public fields `cell_levels`, `cells`, `cell_summary` and
  `cell_summaries` (#1247).
- The compartmental model gives a completed triangle of paid and of its
  second response (the outstanding, or the incurred as fitted) from its
  observed cells and the posterior predictive cells it always keeps, on
  the square's ages, at any percentile levels: `completed(response,
  levels)` on `CompartmentalFit` and `CompartmentalFits` (one segment by
  its keys); Python's `fit.completed("paid")` and
  `fits.completed("outstanding", lob="a")`; R's
  `completed(fit, response = "paid")`. An origin with no observed cell is
  projected from its first age. New public type `CompartmentalResponse`
  (#1247).
- The ODP GLM and the APC GLM give a completed triangle: the latest plus
  the fitted future increments, each projected cell with its analytic
  prediction error (the new `CompletedTriangle::prediction_error` and the
  long table's `rmsep` column), and with `completed_simulated` (Python's
  and R's `levels` or `n_sims`) each cell's standard deviation and
  percentiles from `predict_distribution`, the draws not kept. New public
  field `CompletedTriangle::prediction_error` (#1248).
- Mack's completed triangle gives each projected cell its Mack standard
  error in `prediction_error` (Rust, Python and R), the recursions of the
  origin's standard error stopped at the cell's age, each row's last cell
  the origin's `standard_error`; it matches R ChainLadder's `Mack.S.E`
  (#1249).
- Clark's LDF and Cape Cod methods give a completed triangle:
  `completed(triangle, column)` on `ClarkFit` (Python's
  `fit.completed(triangle, column)`, R's `completed(fit, triangle)`), each
  reserve emerging by the fitted growth curve, an age past the oldest for
  the ultimate unless `max_age` is the last age, and each projected cell's
  standard error in `prediction_error`, the last cell's the origin's
  (#1249).
- The Munich chain ladder gives a completed triangle of paid and of
  incurred: `completed_paid(triangle, column)` and
  `completed_incurred(triangle, column)` on `MunichFit` (Python's
  `fit.completed(triangle, response="incurred")`, R's
  `completed(fit, triangle, response = "incurred")`), both columns
  developed together by the Munich projection, each row ending at the
  Munich ultimate; it matches R ChainLadder's `MCLPaid` and `MCLIncurred`
  (#1249).
- The paid-incurred chain gives a completed paid triangle:
  `completed(triangle, paid)` on `PicFit` (Python's
  `PaidIncurredFit.completed(triangle, "paid")`, R's
  `completed(fit, triangle, "paid")`), each future paid cell its posterior
  mean given the latest paid and incurred, with its prediction error in
  `prediction_error`, each row ending at the fit's ultimate and `std_err`
  (#1249).
- The disposal rate method and case outstanding development give a
  completed triangle: `completed(triangle, column)` on `DisposalFit` and
  `CaseOutstandingFit` (paid), `DisposalFit::completed_counts` (closed
  counts) and `CaseOutstandingFit::completed_incurred` (incurred), each
  with the method's step to ultimate as one more age; Python's methods of
  the same names, and R's `completed(fit, response = "paid")` on a
  `disposal_fit` or `case_outstanding_fit`, which now keep their completed
  triangles (new properties `completed_paid`, `completed_counts`,
  `completed_incurred`). Frequency-severity projects ultimates only (#1249).
- The paid-incurred chain also completes its incurred triangle:
  `PicFit::completed_incurred(triangle, incurred)` (Python's
  `fit.completed(triangle, response="incurred")`, R's
  `completed(fit, triangle, response = "incurred")`), each future incurred
  cell its posterior mean given the latest paid and incurred, with its
  prediction error, each row ending at the fit's ultimate and `std_err`.
  Python's `completed` now takes `column` (default the response's name) in
  place of `paid` (#1249).
- Completed triangles over segments and of latest diagonals: in Rust,
  `completed_segments` on every fit over segments (the chain ladder, Mack,
  Clark, the expected-loss methods, Cape Cod, the ODP and Mack bootstraps,
  `BayesOdpFits`, `MeyersFits`, `CompartmentalFits`; Munich's
  `completed_paid_segments` and `completed_incurred_segments`) returns a
  `SegmentFits<CompletedTriangle>`, whose `to_long` is one long table with
  the key columns; `completed_diagonal(&diagonal)` on `ChainLadderFit`,
  `ExpectedLossFit` and `CapeCodFit` completes a fit of a latest diagonal
  on its pattern's grid, the latest value its only observed cell
  (`completed_diagonal_segments` over segments). Python's `completed` takes
  the segment's keys (`lob="a"`) and `completed_frame` gives every
  segment's table, with `completed_diagonal` and `completed_diagonal_frame`
  for latest diagonals; R's `completed()` takes the keys in `...`, the new
  `completed_frame()` gives the data frame, and a `latest_valuation` in
  `triangle` completes a fit of it (#1250).
