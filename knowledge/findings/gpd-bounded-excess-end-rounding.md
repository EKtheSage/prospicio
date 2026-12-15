---
type: Finding
title: A bounded generalised Pareto's excess integrals were NaN where the width left to the end of the support rounded one unit short
description: "For Gpd with xi < 0 the excess above a retention r is again a generalised Pareto with scale beta + xi r. The width left to the end of the support, -beta / xi - r, and the end of the excess's own support, -(beta + xi r) / xi, are equal but round apart, and ln(1 + xi c / beta') was then of zero or of a negative number: stop_loss, and a layer from an attachment above the location that reaches the end, were NaN from many retentions (the first of 4000 equal steps at xi = -0.7). Fixed by reading such a width as the end."
tags: [prospicio-prob, generalized-pareto, gpd, rounding, bounded-support, stop-loss, layers]
status: draft
generated: { by: claude-code/local-session, at: 2026-12-10T10:30:00Z }
verified: { by: process:ci, at: 2026-12-10T10:30:00Z }
sources:
  - id: code
    resource: ../crates/prospicio-prob/src/evt.rs
    title: gpd_partial_moments and the test a_bounded_gpd_from_any_retention_has_an_expected_excess
---

# Facts

* **What failed:** `Gpd::new(-0.7, 1.0)` at a retention of
  `0.0035714285714285718` returned NaN from `stop_loss`, and so did a layer from
  that attachment whose top was at or beyond the end of the support. The
  limited value and a layer from the location were right, since their
  width is the end as one expression gives it. The defect is older than
  the negative location (#1340) and than the kappa distribution (#1338).
* **Why:** `Gpd::excess_moments(m, b)` hands `gpd_partial_moments` the
  excess's scale `beta' = beta + xi (m - u)` and the width
  `c = min(b - m, -beta / xi - (m - u))`. At the end of the support
  `c = -beta' / xi` exactly, and the function tested `c >= -beta' / xi` to
  take the closed whole integrals. In floats the two sides are computed by
  different routes and differ by a unit in the last place either way.
  When `c` fell below, `xi c / beta'` still rounded to -1 or just below
  it, and `ln_1p` of that is minus infinity or NaN.
* **The fix:** for `xi < 0`, a `c` with `xi (c / beta') <= -1` is read as
  the end. The part of each integral beyond a `y = 1 + xi c / beta'` of
  `2^-52` is of the order of `2^-52` of the whole or less.
* **How it was found:** a unit test of the kappa distribution compares it
  at `h = 1` with `Gpd`'s closed forms at quantiles of the kappa. At
  `k = 0.7`, `p = 0.5` the test passed on Windows and `Gpd::stop_loss`
  was NaN on Linux in CI. The Linux quantile was not printed: that it
  differs from Windows' by a unit in the last place (another `libm`) and
  lands on the failing side is the likely reason, not a measured one. A
  scan of 4000 equal steps of the support, each with its
  two neighbouring floats, for seven `xi < 0` and three scales, failed at
  its first step on Windows before the fix and passes after it, to
  `1e-12` of `S(r) (beta + xi r) / (1 - xi)`.
* **For a new family with a bounded support:** where a closed form
  switches at the end of the support, test the switch at floats on both
  sides of the end as computed by each route that reaches it, not only at
  the end as one expression gives it.
