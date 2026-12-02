---
type: Finding
title: The ODP GLM's simulated cell spread is at least the delta method's
description: On GenIns the standard deviation of each simulated cumulative cell is 1.00 to 1.15 times the delta method's prediction error of the same cell.
tags: [glm, odp, reserving, prediction-error, completed-triangle]
status: stable
generated: { by: claude-code/cloud-session, at: 2026-12-02T04:30:00Z }
sources:
  - id: test
    resource: ../validation/tests/reserving_completed_glm.rs
    title: the_simulated_cells_agree_with_the_analytic_ones
  - id: decision
    resource: ../docs/design/reserving-v02.md
    title: reserving-v02.md decision 38 item 14
---

# Finding

* `OdpGlmFit::completed` gives each projected cell its analytic root mean
  squared error of prediction: the delta method's parameter error plus
  the process error of the sum of the origin's future increments up to
  the cell (Taylor and McGuire, CAS Monograph 3, (5-11) to (5-13)).
* `completed_simulated` with 20,000 simulations of
  `predict_distribution` (mean-preserving normal parameter draws, then
  `phi Poisson(mu / phi)` per cell) gives each cell a standard deviation
  1.00 to 1.15 times that error on GenIns, never below it; the means agree
  with the fitted cells within simulation error.

# Why

* The parameter draws are normal on the log scale, so each cell's mean is
  lognormal in them; the delta method linearises it and misses the
  convexity. The widest gap (1.15) was the second origin's one future
  cell, not a young origin's.

# Use

* A test comparing the two spreads wants a band of about 0.98 to 1.2, not
  a symmetric tolerance.
