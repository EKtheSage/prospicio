---
type: Finding
title: Successive annual claims development results
description: Calendar-year simulations on Taylor-Ashe reconcile with the analytical Mack errors and preserve the one-year draws.
tags: [reserving, bootstrap, mack]
status: stable
generated: { by: codex/local-session, at: 2026-12-12T09:40:00Z }
verified: { by: process:ci, at: 2026-12-12T09:40:00Z }
sources:
  - id: gamma
    resource: ../validation/tests/reserving_bootstrap_gamma_shape.rs
    title: ODP lifetime and annual paths when a gamma shape overflows
  - id: r-path
    resource: ../R/prospicio/tests/test-reserving-bootstrap-options.R
    title: Single-segment draw order and named bootstrap options in R
  - id: annual
    resource: ../validation/tests/reserving_multi_year.rs
    title: Mack annual standard errors, ODP and Mack draw order, and an exact Bornhuetter-Ferguson run-off
---

For the Taylor-Ashe triangle, the standard deviations across 5,000
centred Mack bootstrap paths with volume averaging agree with the
analytical calendar-year errors to within five Monte Carlo standard
errors, by origin and in total, in years one through three.

A simulated path in calendar order keeps the same first-year draws at
longer horizons. In the deterministic Bornhuetter-Ferguson example the
youngest origin develops from 16 through 32 and 48 to 60 against a prior
ultimate of 40. The cumulative result at each year end is the difference
between the opening estimate and the refit on the new observations.

In R the one-year rank correlation option permutes draw rows even for
a one-by-one correlation matrix. A single-segment path would otherwise
ignore that permutation. The multi-year calls reject rank correlation
and preserve first-year order under independent and synchronized draws.[^r-path]

In a three-origin ODP triangle with payments near `1e-20` and a
latest observation of `1e300`, the projected increment and dispersion
can be finite while their ratio overflows. A gamma draw then fails
at every horizon. Disabling process noise permits all three fits.[^gamma]

[^gamma]: ODP gamma shape test.
[^r-path]: R bootstrap option tests.
