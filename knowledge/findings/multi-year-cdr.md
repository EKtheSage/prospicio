---
type: Finding
title: Successive annual claims development results
description: Calendar-year simulations on Taylor-Ashe reconcile with the analytical Mack errors and preserve the one-year draws.
tags: [reserving, bootstrap, mack]
status: stable
generated: { by: codex/local-session, at: 2026-12-12T09:40:00Z }
verified: { by: process:ci, at: 2026-12-12T18:23:00Z }
sources:
  - id: r-path
    resource: ../R/prospicio/tests/test-reserving-bootstrap-options.R
    title: Single-segment draw order and named bootstrap options in R
  - id: annual
    resource: ../validation/tests/reserving_multi_year.rs
    title: Mack annual standard errors, ODP and Mack draw order, and an exact Bornhuetter-Ferguson run-off
  - id: estimators
    resource: ../validation/tests/reserving_annual_estimators.rs
    title: Mixed estimates and rolling windows over successive annual refits
  - id: closing
    resource: ../python/tests/test_reserving_annual_estimators.py
    title: Recover the simulated diagonals and recalculate each closing estimate
  - id: annual-r
    resource: ../R/prospicio/tests/test-reserving-annual-estimators.R
    title: Mixed averages and named exclusions in R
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

On GenIns, giving every age the same four-period window reproduces
the single-setting result draw for draw, including the later bookings.
The mixed case preserves the first year and shorter horizons even with
a tail.[^estimators]

A separate check recovers the new observations by booking all factors
at one while keeping the simulated factors free. The latest observed
amount then equals the booked ultimate. Reconstructing both new diagonals
gives the same closing estimates as the mixed booking with a three-period
simple average and one high ratio dropped at 24 months, regression at
36 months and volume weighting elsewhere.[^closing]

An observed simple average can be valid even when every resample
fails. For cumulative rows (1, 2, 3), (2, 0) and (3), the observed
first ratios are 2 and 0. The second row's latest value is zero, so
both back-calculated increments and their resampled values are zero.
Its first resampled ratio is 0/0. ODP reports the failed simulations
at every horizon, with or without process noise. Separately, finite
means and scales can give an infinite gamma shape. A simulation without
process noise remains possible in that case.[^estimators][^closing][^annual-r]

In a local Windows comparison on 2026-12-12, Python (MSVC) and R
(GNU) used the GenIns selection from the R test[^annual-r], 10,000
simulations with `seed = 1399` and three years. The calls listed the
age settings in opposite orders. For each of Mack and ODP the
opening estimates and provenance agreed exactly. With `process = "none"`
all 1,200,000 annual and cumulative values agreed exactly. With gamma
draws, 28 values differed, by at most 5.59e-9. This check compares two
builds. It gives no guarantee of identical floating-point results
between platforms.

In R the one-year rank correlation option permutes draw rows even for
a one-by-one correlation matrix. A single-segment path would otherwise
ignore that permutation. The multi-year calls reject rank correlation
and preserve first-year order under independent and synchronized draws.[^r-path]

R matches partial argument names only before `...`. Adding `exclude`
beside `exposure` made both `e` and `ex` ambiguous on the one-year calls.
Similarly, adding `terminal_sigmas` beside `triangle` made `t` ambiguous
on the Munich bootstrap. The new names follow `...` in those calls,
so existing abbreviations still resolve to the original arguments.[^r-path]

[^r-path]: R bootstrap option tests.
